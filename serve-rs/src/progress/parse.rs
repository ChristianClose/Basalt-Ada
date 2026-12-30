#[allow(unused_imports)]
use super::*;

/// Every model byte placed: the one bar's part name. Python's `LoadBars.WEIGHTS`.
pub const WEIGHTS: &str = "weights";

/// A part of the start's total, as the engine names it: a destination (`cuda0`, `ram`) or words
/// (`n-gram table`). Python's `_PART`.
pub(super) const PART: &str = r"[A-Za-z][A-Za-z0-9_-]*(?: [A-Za-z][A-Za-z0-9_-]*)*";

/// The `basalt load: stages <target>, ...` line. Python's `_STAGES`.
pub(super) static STAGES: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(&format!(r"^basalt load: stages ({PART}(?:, {PART})*)$")).unwrap());

/// The `basalt load: share <target> <done> <total>` line. Python's `_SHARE`.
pub(super) static SHARE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(&format!(r"^basalt load: share ({PART}) (\d+) (\d+)$")).unwrap());

/// The `basalt load: into <target>` line. Python's `_INTO`.
pub(super) static INTO: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(&format!(r"^basalt load: into ({PART})$")).unwrap());

/// A line's whitespace runs collapsed to single spaces. Python's `" ".join(line.split())`.
pub(super) fn normalize(line: &str) -> String {
    line.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// True when `s` is non-empty and all ASCII digits (Python's `str.isdigit` for these fields).
pub(super) fn is_digits(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_ascii_digit())
}

/// `(target, done, total)` from an engine `basalt load: weights <done> <total>` line, else None.
/// Python's `load_progress`.
pub fn load_progress(line: &str) -> Option<(&str, i64, i64)> {
    let parts: Vec<&str> = line.split_whitespace().collect();
    if parts.len() != 5 || parts[0] != "basalt" || parts[1] != "load:" || parts[2] != WEIGHTS {
        return None;
    }
    Some((parts[2], parts[3].parse().ok()?, parts[4].parse().ok()?))
}

/// `(target, bytes, tokens, kind)` from an engine `basalt load: kv [slot|draft ]<target> <bytes>
/// <tokens>` line (kind `""` for the solo session), else None. Python's `load_kv`.
pub fn load_kv(line: &str) -> Option<(&str, i64, i64, &str)> {
    let parts: Vec<&str> = line.split_whitespace().collect();
    if parts.len() < 3 || parts[0] != "basalt" || parts[1] != "load:" || parts[2] != "kv" {
        return None;
    }
    let mut rest: Vec<&str> = parts[3..].to_vec();
    let kind = if !rest.is_empty() && (rest[0] == "slot" || rest[0] == "draft") {
        rest.remove(0)
    } else {
        ""
    };
    if rest.len() == 3 && is_digits(rest[1]) && is_digits(rest[2]) {
        Some((rest[0], rest[1].parse().ok()?, rest[2].parse().ok()?, kind))
    } else {
        None
    }
}

/// Whether an engine line is `basalt load: planning`: the start is deciding where everything goes.
/// Python's `load_planning`.
pub fn load_planning(line: &str) -> bool {
    line.split_whitespace().eq(["basalt", "load:", "planning"])
}

/// The targets of an engine `basalt load: stages <target>, ...` line, in order, else None. Python's
/// `load_stages`.
pub fn load_stages(line: &str) -> Option<Vec<String>> {
    let normalized = normalize(line);
    let caps = STAGES.captures(&normalized)?;
    Some(caps[1].split(", ").map(|s| s.to_string()).collect())
}

/// `(target, done, total)` from an engine `basalt load: share <target> <done> <total>` line, else
/// None. Python's `load_share`.
pub fn load_share(line: &str) -> Option<(String, i64, i64)> {
    let normalized = normalize(line);
    let caps = SHARE.captures(&normalized)?;
    Some((caps[1].to_string(), caps[2].parse().ok()?, caps[3].parse().ok()?))
}

/// Where the engine places now from a `basalt load: into <target>` line (one of the stages), else
/// None. Python's `load_into`.
pub fn load_into(line: &str) -> Option<String> {
    let normalized = normalize(line);
    let caps = INTO.captures(&normalized)?;
    Some(caps[1].to_string())
}

/// The bytes of the whole start from an engine `basalt load: total <bytes>` line, else None. Python's
/// `load_total`.
pub fn load_total(line: &str) -> Option<i64> {
    let parts: Vec<&str> = line.split_whitespace().collect();
    if parts.len() == 4
        && parts[0] == "basalt"
        && parts[1] == "load:"
        && parts[2] == "total"
        && is_digits(parts[3])
    {
        parts[3].parse().ok()
    } else {
        None
    }
}

/// The text of an engine warning line, else None. Python's `engine_warning`.
pub fn engine_warning(line: &str) -> Option<String> {
    let e = engine_line(line)?;
    if e.level == WARN {
        let t = e.text.trim();
        if !t.is_empty() {
            return Some(t.to_string());
        }
    }
    None
}

/// The text after `RAM floor ` of an engine `basalt generate: RAM floor ...` line, else None. Python's
/// `engine_ram_floor`.
pub fn engine_ram_floor(line: &str) -> Option<String> {
    let e = engine_line(line)?;
    if e.tag == "basalt generate" {
        if let Some(rest) = e.text.strip_prefix("RAM floor ") {
            let t = rest.trim();
            if !t.is_empty() {
                return Some(t.to_string());
            }
        }
    }
    None
}

/// The text of an engine error line, else None. Python's `engine_error`.
pub fn engine_error(line: &str) -> Option<String> {
    let e = engine_line(line)?;
    if e.level == ERR {
        let t = e.text.trim();
        if !t.is_empty() {
            return Some(t.to_string());
        }
    }
    None
}

/// The draft-head failure the start hint speaks of. Python's `DRAFT_HEAD_FAIL`.
pub(super) const DRAFT_HEAD_FAIL: &str = "the draft head does not fit";
/// The advice the start hint gives when the engine said nothing itself. Python's `DRAFT_HEAD_HINT`.
pub(super) const DRAFT_HEAD_HINT: &str = "free VRAM, or run without the drafter (--spec 0)";

/// The bytes of `log` from `offset` to the end, lossily decoded; None when it cannot be read. Python's
/// `open(log, "rb"); f.seek(offset); f.read()`.
pub(super) fn read_from(log: &str, offset: i64) -> Option<String> {
    let mut f = File::open(log).ok()?;
    if f.seek(SeekFrom::Start(offset.max(0) as u64)).is_err() {
        return None;
    }
    let mut buf = Vec::new();
    f.read_to_end(&mut buf).ok()?;
    Some(String::from_utf8_lossy(&buf).into_owned())
}

/// Advice when the start failed because the MTP draft head did not fit the free VRAM; `""` for other
/// failures. Python's `start_failure_hint`.
pub fn start_failure_hint(log: Option<&str>, offset: i64) -> String {
    let log = match log {
        Some(l) if !l.is_empty() => l,
        _ => return String::new(),
    };
    let text = match read_from(log, offset) {
        Some(t) => t,
        None => return String::new(),
    };
    if !text.contains(DRAFT_HEAD_FAIL) {
        return String::new();
    }
    let said: Vec<String> = text
        .lines()
        .filter_map(|x| {
            let e = engine_line(x.trim())?;
            if e.tag == "basalt mtp" && (e.text.contains("draft head over") || e.text.contains("hint:")) {
                Some(e.text)
            } else {
                None
            }
        })
        .collect();
    let joined = if said.is_empty() {
        format!("Hint: {DRAFT_HEAD_HINT}")
    } else {
        said.join(" ")
    };
    format!(". mtp: {DRAFT_HEAD_FAIL}. {joined}")
}

/// The last meaningful log line of this start, without its prefix; `""` when none. Python's
/// `start_last_line`.
pub fn start_last_line(log: Option<&str>, offset: i64) -> String {
    let log = match log {
        Some(l) if !l.is_empty() => l,
        _ => return String::new(),
    };
    let mut f = match File::open(log) {
        Ok(f) => f,
        Err(_) => return String::new(),
    };
    let size = match f.seek(SeekFrom::End(0)) {
        Ok(s) => s as i64,
        Err(_) => return String::new(),
    };
    let start = offset.max(size.saturating_sub(64 * 1024)); // skip earlier starts' lines
    if f.seek(SeekFrom::Start(start.max(0) as u64)).is_err() {
        return String::new();
    }
    let mut buf = Vec::new();
    if f.read_to_end(&mut buf).is_err() {
        return String::new();
    }
    let text = String::from_utf8_lossy(&buf).into_owned();
    let mut lines: Vec<&str> = text.lines().collect();
    if start > offset && !lines.is_empty() {
        lines.remove(0); // not a line cut in half
    }
    for line in lines.iter().rev() {
        let x = unstamp(line.trim()).to_string();
        if x.is_empty() {
            continue;
        }
        match engine_line(&x) {
            None => return x,
            Some(e) if e.level != WARN => return e.text,
            _ => {} // a warning line is not the meaningful last line
        }
    }
    String::new()
}

/// The engine's error lines this start wrote to its log. Python's `start_errors`.
pub fn start_errors(log: Option<&str>, offset: i64) -> Vec<String> {
    let log = match log {
        Some(l) if !l.is_empty() => l,
        _ => return vec![],
    };
    let text = match read_from(log, offset) {
        Some(t) => t,
        None => return vec![],
    };
    text.lines().filter_map(|x| engine_error(unstamp(x.trim()))).collect()
}

