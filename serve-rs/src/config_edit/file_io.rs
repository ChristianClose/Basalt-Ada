#[allow(unused_imports)]
use super::*;

// ===========================================================================
// The file half: config_edit.py's ConfigEditor — the config file of a running server.
//
// A proposal is made against the file on disk and carries nothing else of it (a comment with a
// secret in it never reaches the proposal). Saving is atomic: a temp file beside the target, the
// target's owner and mode, then a rename; the version a save replaces is kept as
// basalt_config.prev.json unless that is this server's own last save. A file that changed since the
// proposal was made is a Conflict, not a silent overwrite.
// ===========================================================================


#[cfg(unix)]
extern "C" {
    fn chown(path: *const c_char, uid: c_uint, gid: c_uint) -> c_int;
    fn access(path: *const c_char, mode: c_int) -> c_int;
}

/// POSIX `W_OK`.
pub(super) const W_OK: c_int = 2;
/// The UTF-8 byte order mark a config file may start with; kept across a save, stripped for editing.
pub(super) const BOM: [u8; 3] = [0xEF, 0xBB, 0xBF];
/// `config_edit.MAX_PACKS`: at most this many packs a view lists.
pub(super) const MAX_PACKS: usize = 100;

/// What stops a change: `Conflict` is Python's `Conflict(ValueError)` — the file is not the one the
/// proposal named — `Value` a plain `ValueError`, `Io` an `OSError` from the file system itself.
#[derive(Debug)]
pub enum EditError {
    Conflict(String),
    Value(String),
    Io(String),
}

impl std::fmt::Display for EditError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EditError::Conflict(m) | EditError::Value(m) | EditError::Io(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for EditError {}

/// Write `path` atomically, readable by whoever could read the file `like` describes and by nobody
/// else: a temp file beside it, the data fsynced, the owner and mode of `like`, then a rename.
/// `_put` in config_edit.py.
pub(super) fn put(path: &Path, data: &[u8], like: &std::fs::Metadata) -> Result<(), std::io::Error> {
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(0);
    let tmp = dir.join(format!(
        ".basalt-config-{}-{}-{nanos}.tmp",
        std::process::id(),
        COUNTER.fetch_add(1, AtomicOrdering::SeqCst)
    ));
    let result = (|| -> Result<(), std::io::Error> {
        let mut file = std::fs::OpenOptions::new().write(true).create_new(true).open(&tmp)?;
        file.write_all(data)?;
        file.flush()?;
        file.sync_all()?;
        drop(file);
        #[cfg(unix)]
        {
            let now = std::fs::metadata(&tmp)?;
            if (now.uid(), now.gid()) != (like.uid(), like.gid()) {
                // a server run by another user keeps the file its owner's
                if let Ok(c) = CString::new(tmp.as_os_str().as_bytes()) {
                    unsafe { chown(c.as_ptr(), like.uid(), like.gid()) };
                }
            }
            std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(like.mode() & 0o7777))?;
        }
        #[cfg(not(unix))]
        std::fs::set_permissions(&tmp, like.permissions())?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}

#[cfg(unix)]
pub(super) fn file_access(path: &Path, mode: c_int) -> bool {
    match CString::new(path.as_os_str().as_bytes()) {
        Ok(c) => (unsafe { access(c.as_ptr(), mode) }) == 0,
        Err(_) => false,
    }
}

#[cfg(not(unix))]
pub(super) fn file_access(path: &Path, _mode: c_int) -> bool {
    std::fs::metadata(path)
        .map(|md| !md.permissions().readonly())
        .unwrap_or(false)
}

/// Run the engine binary and capture its answer, as `subprocess.run(cmd, capture_output=True,
/// text=True)`: the default `probe_run` of a `ConfigEditor`.
pub(super) fn command_probe(cmd: &[String]) -> Result<PlanRun, String> {
    let (program, args) = cmd.split_first().ok_or_else(|| "empty probe command".to_string())?;
    let out = std::process::Command::new(program)
        .args(args)
        .output()
        .map_err(|e| e.to_string())?;
    Ok(PlanRun {
        returncode: out.status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    })
}

pub(super) fn sha256_hex(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    format!("{:x}", hasher.finalize())
}

/// `os.path.expanduser` for a leading `~` (no `~user` lookup: the server runs as one user).
pub(super) fn expanduser(text: &str) -> String {
    if text == "~" || text.starts_with("~/") {
        let home = std::env::var("HOME").unwrap_or_default();
        if text == "~" {
            home
        } else {
            format!("{home}/{}", &text[2..])
        }
    } else {
        text.to_string()
    }
}

/// Python's `os.path.abspath`: join with the working directory when relative, then resolve `.` and
/// `..` lexically (no symlink resolution).
pub(super) fn abs_path(path: &Path) -> PathBuf {
    let joined = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().unwrap_or_default().join(path)
    };
    let mut out = PathBuf::new();
    for component in joined.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            Component::RootDir => {
                out.clear();
                out.push("/");
            }
            Component::Normal(part) => out.push(part),
            Component::Prefix(prefix) => {
                out.clear();
                out.push(prefix.as_os_str());
            }
        }
    }
    out
}

/// Order-independent JSON equality — Python's `dict ==` and `==` between values: objects compare key
/// by key, numbers by value so 1 equals 1.0, lists in order.
pub(super) fn canon_eq(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len() && x.iter().all(|(k, v)| y.get(k).is_some_and(|w| canon_eq(v, w)))
        }
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(x, y)| canon_eq(x, y))
        }
        (Value::Number(x), Value::Number(y)) => match (x.as_i64(), y.as_i64()) {
            (Some(i), Some(j)) => i == j,
            _ => x.as_f64().zip(y.as_f64()).is_some_and(|(i, j)| i == j),
        },
        (Value::Null, Value::Null) => true,
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::String(x), Value::String(y)) => x == y,
        _ => false,
    }
}

/// Python's `type(v).__name__` for a JSON value — `int` and `float` are different types to it.
pub(super) fn py_type_tag(value: &Value) -> &'static str {
    match value {
        Value::Null => "none",
        Value::Bool(_) => "bool",
        Value::Number(n) => {
            if n.as_i64().is_some() || n.as_u64().is_some() {
                "int"
            } else {
                "float"
            }
        }
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

/// `_entry_lines`: one entry as it would be written inside a `"models": [`.
pub(super) fn entry_lines(entries: &[(String, Value)]) -> String {
    let parts: Vec<String> = entries.iter().map(|(k, v)| format!("  {}", member(k, v))).collect();
    format!("{{\n{}\n}}", parts.join(",\n"))
}

/// Python's `shlex.join`: quote a word unless it is made only of safe characters.
pub(super) fn posix_join(words: &[String]) -> String {
    words.iter().map(|w| posix_quote(w)).collect::<Vec<_>>().join(" ")
}

pub(super) fn posix_quote(word: &str) -> String {
    let safe = !word.is_empty()
        && word.chars().all(|c| {
            c.is_alphanumeric() || matches!(c, '_' | '@' | '%' | '+' | '=' | ':' | ',' | '.' | '/' | '-')
        });
    if safe {
        return word.to_string();
    }
    let mut out = String::from("'");
    for c in word.chars() {
        if c == '\'' {
            out.push_str("'\\''");
        } else {
            out.push(c);
        }
    }
    out.push('\'');
    out
}

/// Every key of the `[server]` section: `SERVER_FLAGS`.
pub(super) fn server_flag_names() -> HashSet<String> {
    flag_table::load()
        .get("server")
        .map(|server| server.keys().cloned().collect())
        .unwrap_or_default()
}

/// How a target shows in a proposal and an error: `models[3]`, a block's name, or `"new"`.
pub(super) fn at_shown(at: &Target) -> String {
    match at {
        Target::Block(name) => name.clone(),
        Target::New => "new".to_string(),
        Target::Index(i) => format!("models[{i}]"),
    }
}

/// `-(?!01)\d\d\.basalt$`: a part after the first of a model split in parts.
pub(super) fn is_later_part(name: &str) -> bool {
    let Some(at) = name.rfind('-') else { return false };
    let rest = &name[at + 1..];
    rest.len() == 9
        && rest.as_bytes()[2..] == *b".basalt"
        && rest.as_bytes()[0].is_ascii_digit()
        && rest.as_bytes()[1].is_ascii_digit()
        && &rest[..2] != "01"
}
