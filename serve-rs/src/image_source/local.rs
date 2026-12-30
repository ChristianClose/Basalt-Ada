#[allow(unused_imports)]
use super::*;

// ------------------------------------------------------------------------------------------------ data: URLs
/// Python's `base64.b64decode(payload, validate=True)`: ASCII only, the alphabet `[A-Za-z0-9+/]`, at most two
/// trailing `=`, a data length that is not 1 (mod 4), and complete padding. `None` for anything else.
pub(super) fn decode_b64(payload: &str) -> Option<Vec<u8>> {
    if !payload.is_ascii() {
        return None;
    }
    let bytes = payload.as_bytes();
    let mut end = bytes.len();
    let mut pad = 0usize;
    while end > 0 && pad < 2 && bytes[end - 1] == b'=' {
        pad += 1;
        end -= 1;
    }
    if end > 0 && bytes[end - 1] == b'=' {
        return None; // three or more `=` in a row
    }
    let data = &bytes[..end];
    if !data.iter().all(|&c| c.is_ascii_alphanumeric() || c == b'+' || c == b'/') {
        return None;
    }
    let expected_pad = match data.len() % 4 {
        0 => 0,
        2 => 2,
        3 => 1,
        _ => return None, // a data length of 1 (mod 4)
    };
    if pad != expected_pad {
        return None;
    }
    STANDARD.decode(payload).ok()
}

pub(super) fn read_data(source: &str, kind: &Kind) -> Result<Vec<u8>, ImageError> {
    let (head, payload) = source.split_once(',').ok_or_else(|| {
        ImageError::Value("a data: URL needs a comma before its payload".to_string())
    })?;
    if !head.to_ascii_lowercase().contains(";base64") {
        return Err(ImageError::Value("a data: URL must be base64".to_string()));
    }
    // Line-wrapped base64 is common: the whitespace never counts.
    let payload: String = payload
        .chars()
        .filter(|c| !matches!(c, ' ' | '\t' | '\r' | '\n' | '\u{b}' | '\u{c}'))
        .collect();
    if payload.is_empty() {
        return Err(ImageError::Value("a data: URL's payload is empty".to_string()));
    }
    let cap = kind.max_bytes;
    if payload.len() > (cap + 2) / 3 * 4 {
        // Checked before anything is decoded.
        return Err(ImageError::Value(format!(
            "the {} is larger than {} MiB",
            kind.noun,
            cap >> 20
        )));
    }
    decode_b64(&payload).ok_or_else(|| {
        ImageError::Value("a data: URL's payload is not valid base64".to_string())
    })
}

// ------------------------------------------------------------------------------------------------ files
pub(super) fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                if let Ok(byte) = u8::from_str_radix(hex, 16) {
                    out.push(byte);
                    i += 3;
                    continue;
                }
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// The path of a `file:` URL. `file://C:/x`, which harnesses build by joining strings, reads as the drive path.
/// Anything else after `file://` is a host, a `ValueError`, unless `relative` reads it as a relative path.
pub fn file_url_path(source: &str, windows: bool, relative: bool, decode: bool) -> Result<String, ImageError> {
    let mut rest = source.get(5..).unwrap_or("").to_string();
    if rest.starts_with("//") {
        rest = rest[2..].to_string();
        let drive = drive_re().is_match(&rest);
        if rest.chars().take(10).collect::<String>().to_lowercase() == "localhost/" {
            rest = rest.chars().skip(9).collect();
        } else if !rest.starts_with('/') && !(windows && drive) && !relative {
            return Err(ImageError::Value("a file: URL may not name another host".to_string()));
        }
    }
    let mut path = if decode { percent_decode(&rest) } else { rest.clone() };
    if windows && slash_drive_re().is_match(&path) {
        path = path[1..].to_string();
    }
    Ok(path)
}

pub(super) fn nt_reserved(stem_upper: &str) -> bool {
    if matches!(stem_upper, "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$") {
        return true;
    }
    for prefix in ["COM", "LPT"] {
        if let Some(suffix) = stem_upper.strip_prefix(prefix) {
            let mut chars = suffix.chars();
            if let Some(c) = chars.next() {
                if chars.next().is_none() && "0123456789\u{b9}\u{b2}\u{b3}".contains(c) {
                    return true;
                }
            }
        }
    }
    false
}

/// Forms a remote request may not name on Windows: anything but a plain `C:\...` path. UNC and device paths,
/// drive-relative paths, alternate data streams, reserved device names and names Windows would silently rewrite.
pub fn windows_path_refused(path: &str) -> bool {
    if !drive_re().is_match(path) {
        return true;
    }
    // ntpath.splitdrive(path)[0][1:] != ":" — the drive is exactly two characters ending in a colon.
    if path.len() < 2 || path.as_bytes()[1] != b':' {
        return true;
    }
    let rest = path.get(3..).unwrap_or("");
    for part in rest.split(['\\', '/']) {
        if part.is_empty() || part == "." || part == ".." {
            continue;
        }
        if part.contains([':', '*', '?', '"', '<', '>', '|']) || part.chars().any(|c| (c as u32) < 0x20) {
            return true;
        }
        if part != part.trim_end_matches(['.', ' ']) {
            return true;
        }
        let stem = part.split('.').next().unwrap_or("");
        if nt_reserved(&stem.trim_end_matches(' ').to_uppercase()) {
            return true;
        }
    }
    false
}

pub(super) fn normcase(path: &str) -> String {
    if cfg!(windows) {
        path.to_lowercase().replace('/', "\\")
    } else {
        path.to_string()
    }
}

/// `path` is `root` or below it.
pub(super) fn within(path: &str, root: &str) -> bool {
    let path = normcase(path);
    let root = normcase(root);
    let sep = std::path::MAIN_SEPARATOR;
    path == root || path.starts_with(&format!("{}{sep}", root.trim_end_matches(sep)))
}

pub(super) enum HandleError {
    TooBig,
    Io(std::io::Error),
}

/// The bytes of an open regular file, at most the cap. `TooBig` past the cap, an `Io` error for anything that is
/// not a regular file or cannot be read.
pub(super) fn read_handle(path: &Path, limit: usize) -> Result<Vec<u8>, HandleError> {
    let meta = std::fs::metadata(path).map_err(HandleError::Io)?;
    if !meta.is_file() {
        return Err(HandleError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "not a regular file",
        )));
    }
    if meta.len() as usize > limit {
        return Err(HandleError::TooBig);
    }
    let mut file = std::fs::File::open(path).map_err(HandleError::Io)?;
    let mut buf = Vec::new();
    file.by_ref()
        .take((limit + 1) as u64)
        .read_to_end(&mut buf)
        .map_err(HandleError::Io)?;
    if buf.len() > limit {
        return Err(HandleError::TooBig);
    }
    Ok(buf)
}

/// A file a local client names: read it as it is, a `file:` URL percent-decoded the way a URL is.
pub(super) fn read_local_file(source: &str, allowed: &ImageSources, kind: &Kind) -> Result<Vec<u8>, ImageError> {
    let mut path = source.to_string();
    if source.get(..6).map_or(false, |s| s.eq_ignore_ascii_case("file:/")) {
        path = file_url_path(source, cfg!(windows), true, true)?;
        if source.contains('%') {
            // A client that joined "file://" and a path means a `%` in a name literally, so the undecoded form
            // wins when the decoded one does not exist and the literal one does.
            let literal = file_url_path(source, cfg!(windows), true, false)?;
            let path_exists = Path::new(&path).exists();
            let literal_exists = Path::new(&literal).exists();
            if !path_exists && literal_exists {
                path = literal;
            }
        }
    }
    if path.is_empty() {
        return Err(ImageError::Value(kind.usage.to_string()));
    }
    let p = Path::new(&path);
    let meta = match std::fs::metadata(p) {
        Ok(meta) => meta,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(local_failed(
                allowed,
                &format!("the {} file does not exist", kind.noun),
                &path,
                "",
            ));
        }
        Err(e) => {
            return Err(local_failed(
                allowed,
                &format!("the {} file could not be read", kind.noun),
                &path,
                &e.to_string(),
            ));
        }
    };
    if !meta.is_file() {
        return Err(local_failed(
            allowed,
            &format!("the {} path is not a regular file", kind.noun),
            &path,
            "",
        ));
    }
    match read_handle(p, kind.max_bytes) {
        Ok(bytes) => Ok(bytes),
        Err(HandleError::TooBig) => Err(local_failed(
            allowed,
            &format!("the {} is larger than {} MiB", kind.noun, kind.max_bytes >> 20),
            &path,
            "",
        )),
        Err(HandleError::Io(e)) => Err(local_failed(
            allowed,
            &format!("the {} file could not be read", kind.noun),
            &path,
            &e.to_string(),
        )),
    }
}

/// A file a remote request names: it must resolve under an `--image-dir`. Every refusal reads the same, whether
/// the file exists or not, and nothing outside the directories is opened. The check is on the resolved path: the
/// path as named may reach the directory through a symlink.
pub(super) fn read_allowed_file(source: &str, allowed: &ImageSources, windows: bool, kind: &Kind) -> Result<Vec<u8>, ImageError> {
    let detail = if !allowed.dirs.is_empty() {
        "and the path is not a file under the directories allowed with --image-dir"
    } else {
        "so a file path needs --image-dir on the server"
    };
    let refused = refused(allowed, detail, "kind=path");
    if allowed.dirs.is_empty() {
        return Err(refused);
    }
    let path = if source.get(..6).map_or(false, |s| s.eq_ignore_ascii_case("file:/")) {
        match file_url_path(source, windows, false, true) {
            Ok(path) => path,
            Err(_) => return Err(refused),
        }
    } else {
        source.to_string()
    };
    if path.contains('\0') || !Path::new(&path).is_absolute() || (windows && windows_path_refused(&path)) {
        return Err(refused);
    }
    let real = match std::fs::canonicalize(&path) {
        Ok(real) => real.to_string_lossy().into_owned(),
        Err(_) => return Err(refused),
    };
    let has_root = allowed
        .dirs
        .iter()
        .any(|root| within(&real, root) && real != *root);
    if !has_root {
        return Err(refused);
    }
    match read_handle(Path::new(&real), kind.max_bytes) {
        Ok(bytes) => Ok(bytes),
        Err(HandleError::TooBig) => Err(failed(
            allowed,
            &format!("the {} is larger than {} MiB", kind.noun, kind.max_bytes >> 20),
            "kind=path",
        )),
        Err(HandleError::Io(_)) => Err(refused),
    }
}

