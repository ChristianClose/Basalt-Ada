//! The server's console lines in the compact key=value style — a port of `serve/util/console.py`.
//!
//! `[server] <label>  <key=value ...>` lines are styled by their shape: request completions colour the end
//! reason, load bars paint the progress bar, tagged startup lines colour their label. The four regexes that
//! in Python use look-around (`_KEY`, `_REQUEST_FIELD`, `_LOADED_KEY`, `_END`) are rewritten here to consume
//! their boundary and re-emit it, because the `regex` crate has no look-around. The boundary is always put
//! back verbatim, so the styled text strips back to the original.

#![allow(dead_code)] // TODO(p4-ops): ColorStream (logbuf.rs) and the server's console output consume this.

use regex::{Captures, Regex};
use std::sync::LazyLock;

/// Startup labels are padded to this column before their text.
pub const LABEL_WIDTH: usize = 8;

/// The legend line printed at startup explaining the abbreviations.
pub const LEGEND: &str = "pp=prompt read  tg=generation  c=cached  acc=drafts accepted  dl=tokens per window  \
hit=expert cache  pcie=routed experts over PCIe";

/// Resets every SGR attribute back to the terminal default.
pub const RESET: &str = "\x1b[0m";

const SERVER: &str = "[server]";
const SERVER_PREFIX: &str = "[server] ";
const LOAD_HEAD: &str = "loading model weights";
const ENGINE_LOG_PREFIX: &str = "engine log:";

/// The eight semantic colour roles, shared by [`ANSI`] and [`TRUECOLOR`].
#[derive(Debug, Clone, Copy)]
pub struct Palette {
    pub secondary: &'static str,
    pub value: &'static str,
    pub accent: &'static str,
    pub ok: &'static str,
    pub warn: &'static str,
    pub err: &'static str,
    pub dim: &'static str,
    pub label: &'static str,
}

impl Palette {
    /// The escape code for `role`; panics on an unknown role exactly as Python's `colors[role]` raises KeyError.
    fn code(&self, role: &str) -> &'static str {
        match role {
            "secondary" => self.secondary,
            "value" => self.value,
            "accent" => self.accent,
            "ok" => self.ok,
            "warn" => self.warn,
            "err" => self.err,
            "dim" => self.dim,
            "label" => self.label,
            other => panic!("unknown color role: {other}"),
        }
    }
}

/// The 16-colour fallback palette, used when `COLORTERM` is not truecolor.
pub static ANSI: Palette = Palette {
    secondary: "\x1b[90m",
    value: "\x1b[39m",
    accent: "\x1b[1;96m",
    ok: "\x1b[1;92m",
    warn: "\x1b[1;93m",
    err: "\x1b[1;91m",
    dim: "\x1b[90m",
    label: "\x1b[1m",
};

/// Semantic colours taken from `web/app.css`; ordinary values stay on the terminal foreground.
pub static TRUECOLOR: Palette = Palette {
    accent: "\x1b[1;38;2;255;122;61m",
    ok: "\x1b[1;38;2;163;184;75m",
    warn: "\x1b[1;38;2;233;195;65m",
    err: "\x1b[1;38;2;217;58;91m",
    dim: "\x1b[38;2;126;137;147m",
    secondary: "\x1b[38;2;167;176;184m",
    value: "\x1b[38;2;233;236;238m",
    label: "\x1b[1;38;2;233;236;238m",
};

/// The palette for this terminal: truecolour when `COLORTERM` says so, the 16-colour fallback otherwise.
pub fn palette() -> &'static Palette {
    palette_for(&std::env::var("COLORTERM").unwrap_or_default())
}

fn palette_for(colorterm: &str) -> &'static Palette {
    match colorterm.to_lowercase().as_str() {
        "truecolor" | "24bit" => &TRUECOLOR,
        _ => &ANSI,
    }
}

/// Whether to colour at all: redirected output, `NO_COLOR` and `TERM=dumb` stay plain.
pub fn color_on(is_tty: bool) -> bool {
    color_on_env(
        is_tty,
        std::env::var("NO_COLOR").ok(),
        std::env::var("TERM").ok(),
    )
}

fn color_on_env(is_tty: bool, no_color: Option<String>, term: Option<String>) -> bool {
    let no_color_set = no_color.map_or(false, |v| !v.is_empty());
    let dumb = term.map_or(false, |v| v == "dumb");
    if no_color_set || dumb {
        return false;
    }
    is_tty
}

/// A startup line: the label padded to a column, then the text.
pub fn tagged(label: &str, text: &str) -> String {
    format!("[server] {label:<LABEL_WIDTH$} {text}")
}

fn wrap(text: &str, role: &str, colors: &Palette) -> String {
    if text.is_empty() {
        return String::new();
    }
    format!("{}{}{}", colors.code(role), text, RESET)
}

// The four look-around regexes, rewritten to consume their boundary and re-emit it:
//   _KEY           (?<!\S)[a-zA-Z][\w-]*=                  -> (^|\s)([a-zA-Z][\w-]*=)
//   _REQUEST_FIELD _KEY | (?<!\S)(s\d+|s?|Nt/s)(?!\S)      -> both alternatives prefixed (^|\s); the trailing
//                  (?!\S) is re-checked in the closure because consuming it would eat the next match's boundary.
//   _LOADED_KEY    (?:^|(?<=GiB ))([^=]+?=)(?=\d+\.\d+GiB\b) -> (^|\s)([^=]+?=)(\d+\.\d+GiB)\b; the size is
//                  consumed and re-emitted because the look-ahead cannot be dropped without the lazy key
//                  swallowing the separating space. A single \s boundary (not "GiB ") avoids the overlap where
//                  the previous match would eat the next boundary's "GiB".
//   _END           (?<!\S)end=(\S+)                        -> (^|\s)end=(\S+); the split points are adjusted by
//                  the boundary length so "end=" and the value keep their exact positions.
static RE_KEY: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(^|\s)([a-zA-Z][\w-]*=)").unwrap());
static RE_REQUEST_FIELD: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(^|\s)([a-zA-Z][\w-]*=)|(^|\s)(s(?:\d+|\?)|\d+(?:\.\d+)?t/s)").unwrap()
});
static RE_LOADED_KEY: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(^|\s)([^=]+?=)(\d+\.\d+GiB)\b").unwrap());
static RE_END: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(^|\s)end=(\S+)").unwrap());

static RE_DONE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(s(?:\d+|\?)) (done)(  .*)$").unwrap());
static RE_READ: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(s(?:\d+|\?)) (read)(  .*)$").unwrap());
static RE_TAGGED: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^([a-z]{2,8})( +)(.*)$").unwrap());
static RE_MODEL: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(\S(?:.*?\S)?)( {2,})(.+)$").unwrap());
static RE_LOAD_TARGET_BAR: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(\S+)( +)(\[[=> ]*.*)$").unwrap());
static RE_LOAD_BAR_TAIL: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(\[)([=> ]*)(\])?(.*)$").unwrap());
static RE_LOAD_COUNT_RATE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^( +\d+\.\d+(?:/\d+\.\d+)? GiB)(  \d+ MB/s)?$").unwrap()
});
static RE_LOAD_NO_BAR: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(.*?)(  +\d+\.\d+ GiB)(  \d+ MB/s)?$").unwrap());
static RE_LOAD_SHARE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(.*?)( +)(\d+\.\d+/\d+\.\d+)( *)$").unwrap());

/// Colours the `key=` fields (and, on request lines, slot ids and rates) of `text`.
fn paint_fields(text: &str, colors: &Palette, request: bool) -> String {
    if request {
        RE_REQUEST_FIELD
            .replace_all(text, |caps: &Captures| {
                if let Some(key) = caps.get(2) {
                    // A `key=` field: dim it, re-emitting the boundary.
                    format!("{}{}", &caps[1], wrap(key.as_str(), "dim", colors))
                } else if let Some(tok) = caps.get(4) {
                    // A slot id / rate: colour it only when it ends the word (Python's `(?!\S)`), which is
                    // re-checked here because the boundary was consumed on the left instead.
                    let end = caps.get(0).unwrap().end();
                    let ends_word = text[end..].chars().next().map_or(true, char::is_whitespace);
                    if ends_word {
                        format!("{}{}", &caps[3], wrap(tok.as_str(), "label", colors))
                    } else {
                        caps[0].to_string()
                    }
                } else {
                    caps[0].to_string()
                }
            })
            .into_owned()
    } else {
        RE_KEY
            .replace_all(text, |caps: &Captures| {
                format!("{}{}", &caps[1], wrap(&caps[2], "dim", colors))
            })
            .into_owned()
    }
}

/// Dims each `name=` whose value is a size on a `loaded` destination line.
fn style_loaded_keys(split: &str, colors: &Palette) -> String {
    RE_LOADED_KEY
        .replace_all(split, |caps: &Captures| {
            format!("{}{}{}", &caps[1], wrap(&caps[2], "dim", colors), &caps[3])
        })
        .into_owned()
}

fn outcome_family(end_value: &str) -> &'static str {
    match end_value {
        "stop" => "ok",
        "length" => "warn",
        "error" => "err",
        _ => "label",
    }
}

fn style_load_stage(text: &str, colors: &Palette) -> String {
    if text.is_empty() {
        return String::new();
    }
    if let Some(caps) = RE_LOAD_SHARE.captures(text) {
        return format!(
            "{}{}{}{}",
            wrap(&caps[1], "label", colors),
            &caps[2],
            wrap(&caps[3], "value", colors),
            &caps[4]
        );
    }
    let stripped = text.trim_end_matches(' ');
    format!("{}{}", wrap(stripped, "label", colors), &text[stripped.len()..])
}

fn style_bar_tail(text: &str, colors: &Palette) -> String {
    let caps = match RE_LOAD_BAR_TAIL.captures(text) {
        Some(caps) => caps,
        None => return text.to_string(),
    };
    let mut parts: Vec<String> = vec![wrap(&caps[1], "dim", colors), wrap(&caps[2], "accent", colors)];
    if let Some(close) = caps.get(3) {
        let close = close.as_str();
        if !close.is_empty() {
            parts.push(wrap(close, "dim", colors));
        }
    }
    let rest = caps.get(4).map(|m| m.as_str()).unwrap_or("");
    if !rest.is_empty() {
        if let Some(cm) = RE_LOAD_COUNT_RATE.captures(rest) {
            parts.push(wrap(&cm[1], "label", colors));
            if let Some(rate) = cm.get(2) {
                let rate = rate.as_str();
                if !rate.is_empty() {
                    parts.push(wrap(rate, "secondary", colors));
                }
            }
        } else {
            parts.push(wrap(rest, "label", colors));
        }
    }
    parts.join("")
}

fn style_load_line(body: &str, colors: &Palette) -> String {
    if LOAD_HEAD.starts_with(body) {
        let cut = body.len().min(7);
        return format!(
            "{}{}",
            wrap(&body[..cut], "accent", colors),
            wrap(&body[cut..], "secondary", colors)
        );
    }
    if body.starts_with(LOAD_HEAD) {
        let mut out: Vec<String> = vec![
            wrap("loading", "accent", colors),
            wrap(" model weights", "secondary", colors),
        ];
        let mut rest = &body[LOAD_HEAD.len()..];
        if rest.starts_with(": ") {
            out.push(wrap(": ", "secondary", colors));
            rest = &rest[2..];
        } else if rest == ":" {
            out.push(wrap(":", "secondary", colors));
            return out.join("");
        }
        if let Some(idx) = rest.find('[') {
            out.push(style_load_stage(&rest[..idx], colors));
            out.push(style_bar_tail(&rest[idx..], colors));
            return out.join("");
        }
        if let Some(nb) = RE_LOAD_NO_BAR.captures(rest) {
            out.push(style_load_stage(&nb[1], colors));
            out.push(wrap(&nb[2], "label", colors));
            if let Some(rate) = nb.get(3) {
                out.push(wrap(rate.as_str(), "secondary", colors));
            }
            return out.join("");
        }
        out.push(style_load_stage(rest, colors));
        return out.join("");
    }
    if let Some(tm) = RE_LOAD_TARGET_BAR.captures(body) {
        return format!(
            "{}{}{}",
            wrap(&tm[1], "label", colors),
            &tm[2],
            style_bar_tail(&tm[3], colors)
        );
    }
    body.to_string()
}

/// Style one plain `[server] ` line by its shape. Non-server lines are returned unchanged.
pub fn style_line(line: &str, colors: &Palette, has_erase: bool) -> String {
    if !line.starts_with(SERVER_PREFIX) {
        return line.to_string();
    }
    let prefix = format!("{} ", wrap(SERVER, "dim", colors));
    let body = &line[SERVER_PREFIX.len()..];
    if body.is_empty() {
        return prefix;
    }

    // Request completion: `[server] s1 done  pp=... end=stop ...`
    if let Some(caps) = RE_DONE.captures(body) {
        let slot = &caps[1];
        let tail = &caps[3];
        let (family, styled_tail) = match RE_END.captures(tail) {
            Some(end_caps) => {
                let full = end_caps.get(0).unwrap();
                let boundary = end_caps.get(1).unwrap().as_str();
                let value = end_caps.get(2).unwrap().as_str();
                let family = outcome_family(value);
                // The boundary was consumed by the match; put it back so "end=" keeps its exact position.
                let end_eq = full.start() + boundary.len();
                let before = &tail[..end_eq];
                let after = &tail[full.end()..];
                let styled = format!(
                    "{}{}{}{}",
                    paint_fields(before, colors, true),
                    wrap("end=", "dim", colors),
                    wrap(value, family, colors),
                    paint_fields(after, colors, true)
                );
                (family, styled)
            }
            None => ("label", paint_fields(tail, colors, true)),
        };
        return format!(
            "{}{} {}{}",
            prefix,
            wrap(slot, "label", colors),
            wrap("done", family, colors),
            styled_tail
        );
    }

    // Prompt read progress: `[server] s1 read  pp=...`
    if let Some(caps) = RE_READ.captures(body) {
        return format!(
            "{}{} {}{}",
            prefix,
            wrap(&caps[1], "label", colors),
            wrap("read", "accent", colors),
            paint_fields(&caps[3], colors, true)
        );
    }

    // Live generation status: `[server] live | s1 tg=... | total ...`
    if body.starts_with("live | ") {
        return format!(
            "{}{}{}",
            prefix,
            wrap("live", "accent", colors),
            paint_fields(&body[4..], colors, true)
        );
    }

    // Load progress bar (full or clipped to terminal width)
    if body.starts_with(LOAD_HEAD)
        || (has_erase && LOAD_HEAD.starts_with(body))
        || RE_LOAD_TARGET_BAR.is_match(body)
    {
        return format!("{}{}", prefix, style_load_line(body, colors));
    }

    // Engine log path: keep the path plain even if it contains `=`
    if body.starts_with("engine log: ") {
        return format!(
            "{}{}{}",
            prefix,
            wrap(ENGINE_LOG_PREFIX, "label", colors),
            &body[ENGINE_LOG_PREFIX.len()..]
        );
    }

    // Startup tagged lines: `[server] <label><pad><text>` (padded to LABEL_WIDTH + 1)
    if let Some(caps) = RE_TAGGED.captures(body) {
        let label = &caps[1];
        let pad = &caps[2];
        let text = &caps[3];
        let well_formed =
            (label.len() < LABEL_WIDTH && label.len() + pad.len() == LABEL_WIDTH + 1)
                || ((label == "planning" || label == "starting") && pad == " ");
        if well_formed {
            let role = if label == "ready" || label == "loaded" {
                "ok"
            } else {
                "label"
            };
            let styled_text = if label == "loaded" && text.contains("  ") {
                let (head, split) = text.split_once("  ").unwrap();
                format!("{}  {}", head, style_loaded_keys(split, colors))
            } else {
                paint_fields(text, colors, false)
            };
            return format!(
                "{}{}{}{}",
                prefix,
                wrap(label, role, colors),
                pad,
                styled_text
            );
        }
    }

    // Model startup line: `[server] <Model Name>  <key=val ...>`
    if let Some(caps) = RE_MODEL.captures(body) {
        if RE_KEY.is_match(&caps[3]) {
            return format!(
                "{}{}{}{}",
                prefix,
                wrap(&caps[1], "accent", colors),
                &caps[2],
                paint_fields(&caps[3], colors, false)
            );
        }
    }

    // Any other `[server]` line: dim the prefix and any `key=` fields
    format!("{}{}", prefix, paint_fields(body, colors, false))
}

#[cfg(test)]
#[path = "../test/test_console.rs"]
mod tests;
