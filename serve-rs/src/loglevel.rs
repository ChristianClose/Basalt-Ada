//! The level of a log line, read from the marker its writer put on it. No message text is searched
//! for words.
//!
//! Mirrors `serve/util/loglevel.py`. Markers, one per kind of writer:
//! * engine   `basalt <area>: <text>` -> info; `basalt <area>: warning: <text>` -> warning;
//!            `basalt <area>: error: <text>` -> error (older engines: `basalt warning: <text>`,
//!            `basalt error: <text>`).
//! * server   `[server] <text>` -> info; `[server] warning: <text>` -> warning (a startup block line
//!            reads `warning  <text>`); `[server] error: <text>` -> error.
//! * python   a `Traceback (most recent call last):` block, and the exception line that ends it -> error.
//! * other    anything else (driver and library output, engine tables) -> info.
#![allow(dead_code)] // TODO(p6-util): the consumers (process.py, server.py, logbuf.py, progress.py) land with their own slices.

use std::sync::LazyLock;

use regex::Regex;

/// What the server puts before each engine line it writes to engine.log. Python's `STAMP_FORMAT`.
pub const STAMP_FORMAT: &str = "%m-%d %H:%M:%S ";

/// A line's level when its writer left no marker. Python's `INFO`.
pub const INFO: &str = "info";
/// A line's level when its writer marked it `warning`. Python's `WARN`.
pub const WARN: &str = "warn";
/// A line's level when its writer marked it `error`. Python's `ERR`.
pub const ERR: &str = "err";

/// The time the server stamps before each engine line in engine.log. Python's `STAMP`.
pub static STAMP: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\d{2}-\d{2} \d{2}:\d{2}:\d{2} ").unwrap());

/// The older `basalt warning:/error: <text>` form, checked before the area form. Python's `LEGACY`.
static LEGACY: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)\Abasalt (?P<lvl>warning|error): (?P<text>.*)").unwrap()
});

/// The `basalt <area>: [warning:|error:] <text>` form. Python's `ENGINE`.
static ENGINE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?s)\A(?P<tag>basalt(?:-[a-z]+)?(?: [\w-]+)*):(?: (?P<lvl>warning|error):)? (?P<text>.*)",
    )
    .unwrap()
});

/// The `[server] ` prefix and the optional level marker that follows it. Python's `SERVER`.
static SERVER: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\A\[server\] (?:(?P<lvl>warning|error)(?:: | {2,}))?").unwrap()
});

/// A Python traceback's opening line. Python's `TRACEBACK`.
const TRACEBACK: &str = "Traceback (most recent call last):";

/// The two lines that chain one exception to the next. Python's `CHAINED`.
const CHAINED: [&str; 2] = [
    "During handling of the above exception",
    "The above exception was the direct cause",
];

/// The marker word to the level it states; INFO for anything else (including no marker at all).
fn level_name(lvl: Option<&str>) -> &'static str {
    match lvl {
        Some("warning") => WARN,
        Some("error") => ERR,
        _ => INFO,
    }
}

/// The line without the time the server put before it in engine.log; a line without one comes back
/// as it is. Python's `unstamp`.
pub fn unstamp(line: &str) -> &str {
    match STAMP.find(line) {
        Some(m) if m.start() == 0 => &line[m.end()..],
        _ => line,
    }
}

/// One engine log line's parts. Python's `EngineLine` (`NamedTuple`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngineLine {
    /// "basalt generate"; "basalt" for a line of no area.
    pub tag: String,
    /// INFO, WARN or ERR.
    pub level: &'static str,
    /// The message, without the tag and the marker.
    pub text: String,
}

/// The parts of an engine log line, or None when the line is not one. Python's `engine_line`.
pub fn engine_line(line: &str) -> Option<EngineLine> {
    let line = unstamp(line);
    if let Some(caps) = LEGACY.captures(line) {
        return Some(EngineLine {
            tag: "basalt".to_string(),
            level: level_name(caps.name("lvl").map(|m| m.as_str())),
            text: caps.name("text").map(|m| m.as_str()).unwrap_or("").to_string(),
        });
    }
    if let Some(caps) = ENGINE.captures(line) {
        return Some(EngineLine {
            tag: caps.name("tag").map(|m| m.as_str()).unwrap_or("").to_string(),
            level: level_name(caps.name("lvl").map(|m| m.as_str())),
            text: caps.name("text").map(|m| m.as_str()).unwrap_or("").to_string(),
        });
    }
    None
}

/// The level a `[server] ` line states, or None when the line is not a server line. Python's
/// `server_level`.
pub fn server_level(line: &str) -> Option<&'static str> {
    let caps = SERVER.captures(line)?;
    Some(level_name(caps.name("lvl").map(|m| m.as_str())))
}

/// Reads the level of the lines of one stream, in order (a traceback spans lines). Python's
/// `LevelReader`.
#[derive(Default)]
pub struct LevelReader {
    in_traceback: bool,
}

impl LevelReader {
    /// A reader that starts outside a traceback.
    pub fn new() -> Self {
        Self { in_traceback: false }
    }

    /// The level of one line, updating the traceback state. Python's `LevelReader.read`.
    pub fn read(&mut self, line: &str) -> &'static str {
        let line = unstamp(line);
        if line.starts_with(TRACEBACK) {
            self.in_traceback = true;
            return ERR;
        }
        if CHAINED.iter().any(|chain| line.starts_with(chain)) {
            self.in_traceback = false;
            return ERR;
        }
        if self.in_traceback {
            // The exception line — not indented, not blank — ends the block.
            if !line.starts_with(' ') && !line.starts_with('\t') && !line.trim().is_empty() {
                self.in_traceback = false;
            }
            return ERR;
        }
        if let Some(e) = engine_line(line) {
            return e.level;
        }
        server_level(line).unwrap_or(INFO)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(reader: &mut LevelReader, lines: &[&str]) -> Vec<&'static str> {
        lines.iter().map(|line| reader.read(line)).collect()
    }

    #[test]
    fn engine_markers() {
        let mut reader = LevelReader::new();
        assert_eq!(
            read(
                &mut reader,
                &[
                    "basalt generate: ready",
                    "basalt generate: warning: low",
                    "basalt serve: error: x",
                    "basalt: error: CUDA out of memory",
                    "basalt batch adapt: window 3: 2 swaps",
                    "basalt-bench: warning: NVML is unavailable",
                ]
            ),
            vec![INFO, WARN, ERR, ERR, INFO, WARN]
        );
    }

    #[test]
    fn a_stamp_before_the_line_changes_nothing() {
        let mut reader = LevelReader::new();
        assert_eq!(
            read(
                &mut reader,
                &[
                    "11-26 09:15:02 basalt serve: warning: low",
                    "11-26 09:15:03 basalt serve: ready",
                    "11-26 09:15:04 Traceback (most recent call last):",
                    "11-26 09:15:04   File x",
                    "11-26 09:15:04 ValueError: x",
                    "11-26 09:15:05 basalt serve: ready",
                ]
            ),
            vec![WARN, INFO, ERR, ERR, ERR, INFO]
        );
        let e = engine_line("11-26 09:15:02 basalt serve: warning: low").unwrap();
        assert_eq!((e.tag.as_str(), e.level, e.text.as_str()), ("basalt serve", WARN, "low"));
    }

    #[test]
    fn older_engine_markers() {
        let mut reader = LevelReader::new();
        assert_eq!(
            read(&mut reader, &["basalt error: boom", "basalt warning: slow disk"]),
            vec![ERR, WARN]
        );
    }

    #[test]
    fn words_decide_nothing() {
        for text in [
            "basalt serve: no error, 0 failures",
            "basalt generate: failed over to the CPU path",
            "basalt load: cuda0 10 100",
            "basalt serve: prompt 5 tokens = 0 reused, error=0",
            "request failed with a timeout",
            "WARNING: low on RAM",
            "CUDA error: out of memory",
            "a fatal exception was aborted",
            "[server] stuck? no, retrying is not a marker",
        ] {
            let mut reader = LevelReader::new();
            assert_eq!(read(&mut reader, &[text]), vec![INFO], "{text}");
        }
    }

    #[test]
    fn server_markers() {
        let mut reader = LevelReader::new();
        assert_eq!(
            read(
                &mut reader,
                &[
                    "[server] ready",
                    "[server] warning: no API key",
                    "[server] error: boom",
                    "[server] error-free run",
                ]
            ),
            vec![INFO, WARN, ERR, INFO]
        );
    }

    #[test]
    fn a_traceback_is_an_error_to_its_last_line() {
        let mut reader = LevelReader::new();
        assert_eq!(
            read(
                &mut reader,
                &[
                    "ready",
                    "Traceback (most recent call last):",
                    "  File \"x.py\", line 3, in f",
                    "    g()",
                    "ValueError: nope",
                    "[server] ready",
                ]
            ),
            vec![INFO, ERR, ERR, ERR, ERR, INFO]
        );
        let mut reader = LevelReader::new();
        assert_eq!(
            read(
                &mut reader,
                &[
                    "Traceback (most recent call last):",
                    "  x",
                    "KeyError: 1",
                    "During handling of the above exception, another exception occurred:",
                    "Traceback (most recent call last):",
                    "  y",
                    "OSError: 2",
                    "ok",
                ]
            ),
            vec![ERR, ERR, ERR, ERR, ERR, ERR, ERR, INFO]
        );
    }

    #[test]
    fn engine_line_parts() {
        let e = engine_line("basalt mtp: warning: the draft head over 5 tokens").unwrap();
        assert_eq!(
            (e.tag.as_str(), e.level, e.text.as_str()),
            ("basalt mtp", WARN, "the draft head over 5 tokens")
        );
        assert_eq!(
            engine_line("basalt error: x"),
            Some(EngineLine {
                tag: "basalt".to_string(),
                level: ERR,
                text: "x".to_string(),
            })
        );
        assert_eq!(engine_line("CUDA error: x"), None);
        assert_eq!(engine_line("  chunk share 0.50: 12 ms"), None);
    }
}