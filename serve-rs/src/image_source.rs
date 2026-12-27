//! The bytes of one image (or, with `VIDEO`, video) a request names, under the server's image-source policy: a
//! `data:` URL, an http(s) URL, or a local file path. A remote client may name only the hosts and directories the
//! operator allowed, and a name must resolve to public addresses only before the connection is made (SSRF
//! protection); the connection is then pinned to a checked address, with no redirect and no proxy.
//!
//! Port of `serve/engine/image_source.py`. The pure half — the policy types, `is_ip`, `shown`, `parse_url_host`,
//! `is_public_address` (this module's own CIDR tables, so the answer is the same on every platform),
//! `image_sources_of`, the refusal/failed helpers, `file_url_path`, `windows_path_refused`, `_within`, the `data:`
//! reader and the local-file readers — is ported here and tested, together with the pinned HTTP client
//! (`read_allowed_url`, `read_local_url`): an SSRF-safe resolve, a connection pinned to a checked address, no
//! proxy, and a per-policy redirect stance. Every read runs under `_bounded`: a detached thread with the
//! `IMAGE_READ_S` deadline, so a slow host, a name lookup or a dead mount is refused rather than left to hang.
#![allow(dead_code)] // TODO(p3-vision): remove once every caller lands.

use std::io::Read as _;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, ToSocketAddrs};
use std::path::Path;
use std::sync::LazyLock;
use std::time::Duration;

use base64::{engine::general_purpose::STANDARD, Engine as _};
use regex::Regex;

// ------------------------------------------------------------------------------------------------ limits
/// One image's bytes, from any source.
pub const IMAGE_MAX_BYTES: usize = 32 << 20;
/// One video's bytes, from any source (a minute of 4K is 300-400 MB).
pub const VIDEO_MAX_BYTES: usize = 1 << 30;
/// One source's whole read, name lookup and connect included.
pub const IMAGE_READ_S: f64 = 60.0;
const USER_AGENT: &str = "local-server";
const USAGE: &str = "an image must be a data: URL, an http(s) URL or a local file path";
const POLICY: &str = "image source refused by server policy";
const DATA_WORKS: &str = "A data: URL always works.";

/// What is read: its name in messages, its byte cap and its usage line.
#[derive(Clone, Copy)]
pub struct Kind {
    pub noun: &'static str,
    pub max_bytes: usize,
    pub usage: &'static str,
}

pub const IMAGE: Kind = Kind {
    noun: "image",
    max_bytes: IMAGE_MAX_BYTES,
    usage: USAGE,
};
pub const VIDEO: Kind = Kind {
    noun: "video",
    max_bytes: VIDEO_MAX_BYTES,
    usage: "a video must be a data: URL, an http(s) URL or a local file path",
};

/// What one request may name. `url_hosts`: (host, port or `None` for the scheme's default). `dirs`: real paths.
/// `remote_only`: no request counts as local. `local`, `why` and `peer` come from the request's connection.
#[derive(Clone)]
pub struct ImageSources {
    pub url_hosts: Vec<(String, Option<u16>)>,
    pub dirs: Vec<String>,
    pub remote_only: bool,
    pub local: bool,
    pub why: String,
    pub peer: String,
}

impl Default for ImageSources {
    fn default() -> Self {
        ImageSources {
            url_hosts: Vec::new(),
            dirs: Vec::new(),
            remote_only: false,
            local: false,
            why: "no-peer".to_string(),
            peer: String::new(),
        }
    }
}

/// A refused or failed source: `message` is for the client, `log_line` for the operator. `Value` is the Python
/// `ValueError` (usage, a cap, a malformed source) that callers re-raise unchanged; `Refused` is `ImageRefused`.
#[derive(Debug)]
pub enum ImageError {
    Value(String),
    Refused { message: String, log_line: String },
}

impl ImageError {
    /// The client-facing message (Python's `str(e)`).
    pub fn message(&self) -> &str {
        match self {
            ImageError::Value(m) => m,
            ImageError::Refused { message, .. } => message,
        }
    }
    /// The operator-facing line (Python's `e.log_line`); a `Value` carries none, so its message stands in.
    pub fn log_line(&self) -> &str {
        match self {
            ImageError::Value(m) => m,
            ImageError::Refused { log_line, .. } => log_line,
        }
    }
}

impl std::fmt::Display for ImageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.message())
    }
}
impl std::error::Error for ImageError {}

// ------------------------------------------------------------------------------------------------ is_ip, shown
/// `name` is a bare IP literal. An IPv6 `%scope` is part of the literal (Python's `ipaddress` accepts it).
pub fn is_ip(name: &str) -> bool {
    let addr = name.split('%').next().unwrap_or(name);
    addr.parse::<IpAddr>().is_ok()
}

/// Client-named text as one safe, short line: no line ends or terminal escapes get through. Python's
/// `ascii(str(text)[:200])` — a quoted literal with the backslash, the quote, the controls and every non-ASCII
/// character escaped.
pub fn shown(text: &str) -> String {
    let t: String = text.chars().take(200).collect();
    ascii_repr(&t)
}

fn ascii_repr(s: &str) -> String {
    // Python picks double quotes only when the string holds a `'` and no `"`.
    let quote = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for c in s.chars() {
        let cp = c as u32;
        if c == '\\' {
            out.push_str("\\\\");
        } else if c == quote {
            out.push('\\');
            out.push(c);
        } else if c == '\n' {
            out.push_str("\\n");
        } else if c == '\r' {
            out.push_str("\\r");
        } else if c == '\t' {
            out.push_str("\\t");
        } else if cp >= 0x20 && cp < 0x7f {
            out.push(c); // printable ASCII
        } else if cp < 0x100 {
            out.push_str(&format!("\\x{cp:02x}"));
        } else if cp < 0x10000 {
            out.push_str(&format!("\\u{cp:04x}"));
        } else {
            out.push_str(&format!("\\U{cp:08x}"));
        }
    }
    out.push(quote);
    out
}

/// The operator-facing reason a client counts as remote, by its `why` key.
fn why_text(why: &str) -> &'static str {
    match why {
        "peer" => "this client is not on the server's machine",
        "no-peer" => "the client's address is unknown",
        "forwarded" => "the request came through a proxy",
        "headers" => "the request's headers are malformed",
        "host" => "the request's Host is not a loopback name",
        "origin" => "the request came from a web page",
        "remote-only" => "the server treats every client as remote (--image-remote-only)",
        _ => "the client's address is unknown",
    }
}

// ------------------------------------------------------------------------------------------------ regular expressions
fn scheme_re() -> &'static Regex {
    // `.match` in Python: anchored at the start, and two letters at least (`c://x` is a drive, not a scheme).
    static RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\A[a-z][a-z0-9+.-]+://").unwrap());
    &RE
}

fn entry_re() -> &'static Regex {
    static RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"\A(\[[0-9a-f:.]+\]|[a-z0-9._-]+)(?::([0-9]{1,5}))?\z").unwrap());
    &RE
}

fn drive_re() -> &'static Regex {
    static RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\A[A-Za-z]:[\\/]").unwrap());
    &RE
}

fn slash_drive_re() -> &'static Regex {
    static RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\A/[A-Za-z]:[\\/]").unwrap());
    &RE
}

// ------------------------------------------------------------------------------------------------ host parsing
/// A `--image-url-host` entry, `HOST` or `HOST:PORT` (`[ADDR]` for IPv6), as (host, port). No wildcards.
pub fn parse_url_host(text: &str) -> Result<(String, Option<u16>), ImageError> {
    let lowered = text.trim().to_lowercase();
    let invalid = || ImageError::Value(format!("expected HOST or HOST:PORT, not {text:?}"));
    let (host, port_text) = match entry_re().captures(&lowered) {
        Some(caps) => (
            caps.get(1).map_or("", |m| m.as_str()).to_string(),
            caps.get(2).map(|m| m.as_str().to_string()),
        ),
        None => (String::new(), None),
    };
    // The port is checked as a number before it is narrowed: `a.example:70000` is refused, not wrapped.
    let port_num = port_text.as_deref().and_then(|p| p.parse::<u32>().ok());
    let bad = host.is_empty()
        || host.starts_with('.')
        || host.ends_with('.')
        || host.contains("..")
        || port_num.map_or(false, |p| p == 0 || p >= 65536);
    if bad {
        return Err(invalid());
    }
    let host = if host.starts_with('[') {
        let inner = host[1..host.len().saturating_sub(1)].to_string();
        match inner.parse::<Ipv6Addr>() {
            Ok(v6) => v6.to_string(),
            Err(_) => return Err(invalid()),
        }
    } else {
        host
    };
    let port = port_num.and_then(|p| u16::try_from(p).ok());
    Ok((canonical_host(&host), port))
}

/// Python's `str(ipaddress.ip_address(host))`: an IP literal is normalised, a name is left as it is.
fn canonical_host(host: &str) -> String {
    let addr = host.split('%').next().unwrap_or(host);
    if let Ok(v4) = addr.parse::<Ipv4Addr>() {
        return v4.to_string();
    }
    if let Ok(v6) = addr.parse::<Ipv6Addr>() {
        return v6.to_string();
    }
    host.to_string()
}

// ------------------------------------------------------------------------------------------------ the public-address tables
// Not `ipaddress`'s is_global and friends: their answers differ between Python releases, so this module keeps its
// own tables and the answer is the same everywhere.
fn v4_net(spec: &str) -> (u32, u32) {
    let (addr, bits) = spec.split_once('/').expect("a CIDR spec has a /bits");
    let ip: Ipv4Addr = addr.parse().expect("a valid IPv4 address");
    (u32::from(ip), bits.parse().expect("a valid prefix"))
}

fn v6_net(spec: &str) -> (u128, u32) {
    let (addr, bits) = spec.split_once('/').expect("a CIDR spec has a /bits");
    let ip: Ipv6Addr = addr.parse().expect("a valid IPv6 address");
    (u128::from(ip), bits.parse().expect("a valid prefix"))
}

fn v4_not_public() -> &'static [(u32, u32)] {
    static TABLE: LazyLock<Vec<(u32, u32)>> = LazyLock::new(|| {
        [
            "0.0.0.0/8", "10.0.0.0/8", "100.64.0.0/10", "127.0.0.0/8", "169.254.0.0/16", "172.16.0.0/12",
            "192.0.0.0/24", "192.0.2.0/24", "192.31.196.0/24", "192.52.193.0/24", "192.88.99.0/24",
            "192.168.0.0/16", "192.175.48.0/24", "198.18.0.0/15", "198.51.100.0/24", "203.0.113.0/24",
            "224.0.0.0/4", "240.0.0.0/4",
        ]
        .iter()
        .map(|s| v4_net(s))
        .collect()
    });
    &TABLE
}

fn v6_unicast() -> (u128, u32) {
    static NET: LazyLock<(u128, u32)> = LazyLock::new(|| v6_net("2000::/3"));
    *NET
}

fn v6_not_public() -> &'static [(u128, u32)] {
    static TABLE: LazyLock<Vec<(u128, u32)>> = LazyLock::new(|| {
        ["2001::/23", "2001:db8::/32", "2002::/16", "2620:4f:8000::/48", "3fff::/20"]
            .iter()
            .map(|s| v6_net(s))
            .collect()
    });
    &TABLE
}

fn in_v4(ip: Ipv4Addr, net: &(u32, u32)) -> bool {
    let (network, bits) = *net;
    let ip = u32::from(ip);
    if bits == 0 {
        return true;
    }
    let mask = !0u32 << (32 - bits);
    ip & mask == network & mask
}

fn in_v6(ip: Ipv6Addr, net: &(u128, u32)) -> bool {
    let (network, bits) = *net;
    let ip = u128::from(ip);
    if bits == 0 {
        return true;
    }
    let mask = !0u128 << (128 - bits);
    ip & mask == network & mask
}

/// An address on the public internet, by this module's own tables. A `%scope` id (IPv6) is never public, and
/// anything that is not a clean literal is not public either.
pub fn is_public_address(text: &str) -> bool {
    let (addr, scoped) = match text.split_once('%') {
        Some((a, _)) => (a, true),
        None => (text, false),
    };
    let ip: IpAddr = if let Ok(v6) = addr.parse::<Ipv6Addr>() {
        IpAddr::V6(v6)
    } else if let Ok(v4) = addr.parse::<Ipv4Addr>() {
        IpAddr::V4(v4)
    } else {
        return false;
    };
    if scoped {
        return false;
    }
    match ip {
        IpAddr::V4(v4) => !v4_not_public().iter().any(|net| in_v4(v4, net)),
        IpAddr::V6(v6) => {
            in_v6(v6, &v6_unicast()) && !v6_not_public().iter().any(|net| in_v6(v6, net))
        }
    }
}

// ------------------------------------------------------------------------------------------------ the operator's settings
fn expanduser(path: &str) -> String {
    if path == "~" {
        return std::env::var("HOME").unwrap_or_else(|_| "~".to_string());
    }
    if let Some(rest) = path.strip_prefix("~/") {
        let home = std::env::var("HOME").unwrap_or_default();
        return format!("{home}/{rest}");
    }
    path.to_string()
}

/// The operator's settings: `--image-url-host`, `--image-dir`, `--image-remote-only`. A `ValueError` on a bad
/// entry. Duplicates drop out, in the order they were given.
pub fn image_sources_of(
    hosts: &[&str],
    dirs: &[&str],
    remote_only: bool,
) -> Result<ImageSources, ImageError> {
    let mut url_hosts: Vec<(String, Option<u16>)> = Vec::new();
    for h in hosts {
        let parsed = parse_url_host(h)?;
        if !url_hosts.contains(&parsed) {
            url_hosts.push(parsed);
        }
    }
    let mut out: Vec<String> = Vec::new();
    for d in dirs {
        let real = std::fs::canonicalize(expanduser(d))
            .map_err(|_| ImageError::Value(format!("--image-dir {d}: not a directory")))?;
        if !real.is_dir() {
            return Err(ImageError::Value(format!("--image-dir {d}: not a directory")));
        }
        let real = real.to_string_lossy().into_owned();
        if !out.contains(&real) {
            out.push(real);
        }
    }
    Ok(ImageSources {
        url_hosts,
        dirs: out,
        remote_only,
        ..ImageSources::default()
    })
}

// ------------------------------------------------------------------------------------------------ the refusals
fn refused(allowed: &ImageSources, what: &str, detail: &str) -> ImageError {
    let why = why_text(&allowed.why);
    ImageError::Refused {
        message: format!("{POLICY}: {why}, {what}. {DATA_WORKS}"),
        log_line: format!("{POLICY}: peer={} why={} {}", shown(&allowed.peer), allowed.why, detail)
            .trim_end()
            .to_string(),
    }
}

fn failed(allowed: &ImageSources, message: &str, detail: &str) -> ImageError {
    ImageError::Refused {
        message: message.to_string(),
        log_line: format!("{message}: peer={} {}", shown(&allowed.peer), detail)
            .trim_end()
            .to_string(),
    }
}

/// A local client's specific error: it names the source and the reason. The log, which other clients may read,
/// does not.
fn local_failed(allowed: &ImageSources, message: &str, source: &str, reason: &str) -> ImageError {
    let said = if reason.is_empty() {
        message.to_string()
    } else {
        format!("{message} ({reason})")
    };
    ImageError::Refused {
        message: format!("{said}: {}", shown(source)),
        log_line: format!("{message}: peer={}", shown(&allowed.peer)),
    }
}

/// The host of a URL, for the log: never its credentials, path or query.
fn url_host_of(source: &str) -> String {
    match url_hostname(source) {
        Some(host) => shown(&host),
        None => "''".to_string(),
    }
}

/// A minimal `urllib.parse.urlsplit(source).hostname`: lower-cased, without credentials or port.
fn url_hostname(source: &str) -> Option<String> {
    let after = source.split_once("://").map_or(source, |(_, rest)| rest);
    let authority = after.split(['/', '?', '#']).next().unwrap_or("");
    let authority = authority.rsplit_once('@').map_or(authority, |(_, host)| host);
    let host = if let Some(rest) = authority.strip_prefix('[') {
        let end = rest.find(']')?;
        rest[..end].to_lowercase()
    } else {
        match authority.rsplit_once(':') {
            Some((host, port)) if !port.is_empty() && port.bytes().all(|c| c.is_ascii_digit()) => {
                host.to_lowercase()
            }
            _ => authority.to_lowercase(),
        }
    };
    if host.is_empty() {
        None
    } else {
        Some(host)
    }
}

// ------------------------------------------------------------------------------------------------ data: URLs
/// Python's `base64.b64decode(payload, validate=True)`: ASCII only, the alphabet `[A-Za-z0-9+/]`, at most two
/// trailing `=`, a data length that is not 1 (mod 4), and complete padding. `None` for anything else.
fn decode_b64(payload: &str) -> Option<Vec<u8>> {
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

fn read_data(source: &str, kind: &Kind) -> Result<Vec<u8>, ImageError> {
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
fn percent_decode(s: &str) -> String {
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

fn nt_reserved(stem_upper: &str) -> bool {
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

fn normcase(path: &str) -> String {
    if cfg!(windows) {
        path.to_lowercase().replace('/', "\\")
    } else {
        path.to_string()
    }
}

/// `path` is `root` or below it.
fn within(path: &str, root: &str) -> bool {
    let path = normcase(path);
    let root = normcase(root);
    let sep = std::path::MAIN_SEPARATOR;
    path == root || path.starts_with(&format!("{}{sep}", root.trim_end_matches(sep)))
}

enum HandleError {
    TooBig,
    Io(std::io::Error),
}

/// The bytes of an open regular file, at most the cap. `TooBig` past the cap, an `Io` error for anything that is
/// not a regular file or cannot be read.
fn read_handle(path: &Path, limit: usize) -> Result<Vec<u8>, HandleError> {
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
fn read_local_file(source: &str, allowed: &ImageSources, kind: &Kind) -> Result<Vec<u8>, ImageError> {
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
fn read_allowed_file(source: &str, allowed: &ImageSources, windows: bool, kind: &Kind) -> Result<Vec<u8>, ImageError> {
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

// ------------------------------------------------------------------------------------------------ URLs
/// The response body, capped: a `write` past the cap is the `OverflowError` `_read_response` raises, signalled by
/// `overflow` so `copy_to` stops at the cap instead of buffering a hostile body in full.
struct BodyCap {
    buf: Vec<u8>,
    limit: usize,
    overflow: bool,
}

impl std::io::Write for BodyCap {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        if self.buf.len().saturating_add(data.len()) > self.limit {
            self.overflow = true;
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "larger than the cap"));
        }
        self.buf.extend_from_slice(data);
        Ok(data.len())
    }

    fn write_all(&mut self, mut data: &[u8]) -> std::io::Result<()> {
        while !data.is_empty() {
            let n = self.write(data)?;
            data = &data[n..];
        }
        Ok(())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// The refusal `_bounded` raises when a fetch outlives `IMAGE_READ_S`: a slow host's connection is ended at the
/// deadline. For a local client the source is named; the log always names the peer.
fn timeout_refused(allowed: &ImageSources, kind: &Kind, source: &str) -> ImageError {
    let message = format!("the {} source did not answer within {:.0} s", kind.noun, IMAGE_READ_S);
    ImageError::Refused {
        message: if allowed.local {
            format!("{message}: {}", shown(source))
        } else {
            message.clone()
        },
        log_line: format!("{message}: peer={}", shown(&allowed.peer)),
    }
}

/// `_bounded`: run `read` on a detached `image-read` thread and give it `deadline` to answer. A read that outlives
/// the deadline is refused the way Python refuses it. A URL read also carries the request's own timeout (the same
/// length), which ends its lingering thread shortly after; a name lookup or a dead mount cannot be ended and leaves
/// its thread to the system, as a daemon.
fn bounded(
    read: impl FnOnce() -> Result<Vec<u8>, ImageError> + Send + 'static,
    allowed: &ImageSources,
    source: &str,
    kind: &Kind,
    deadline: Duration,
) -> Result<Vec<u8>, ImageError> {
    let (tx, rx) = std::sync::mpsc::channel();
    let spawned = std::thread::Builder::new()
        .name("image-read".into())
        .spawn(move || {
            let _ = tx.send(read());
        });
    if spawned.is_err() {
        return Err(timeout_refused(allowed, kind, source));
    }
    match rx.recv_timeout(deadline) {
        Ok(result) => result,
        Err(_) => Err(timeout_refused(allowed, kind, source)),
    }
}

/// `urllib.parse.urlsplit` for the parts `_read_allowed_url` reads: the scheme, the host (lower-cased, without
/// credentials or port), the port, and whether the URL carried credentials. A port that is not a number, or is out
/// of range, is the `ValueError` urlsplit raises — an `Err` here.
fn split_url(source: &str) -> Result<(String, String, Option<u16>, bool), ImageError> {
    let invalid = || ImageError::Value(format!("unsupported URL: {source:?}"));
    let (scheme, rest) = match source.split_once("://") {
        Some((scheme, rest)) => (scheme.to_lowercase(), rest),
        None => (String::new(), source),
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let (credentials, hostport) = match authority.rsplit_once('@') {
        Some((_, hostport)) => (true, hostport),
        None => (false, authority),
    };
    let (host, port_text): (String, Option<&str>) = if let Some(bracketed) = hostport.strip_prefix('[') {
        let end = bracketed.find(']').ok_or_else(invalid)?;
        let rest = &bracketed[end + 1..];
        let port = match rest {
            "" => None,
            _ if rest.starts_with(':') => Some(&rest[1..]),
            _ => return Err(invalid()),
        };
        (bracketed[..end].to_lowercase(), port)
    } else {
        match hostport.rsplit_once(':') {
            Some((host, port)) => (host.to_lowercase(), Some(port)),
            None => (hostport.to_lowercase(), None),
        }
    };
    if host.is_empty() {
        return Err(invalid());
    }
    let port = match port_text {
        None => None,
        Some("") => None, // "host:" names no port.
        Some(text) => Some(text.parse::<u16>().map_err(|_| invalid())?),
    };
    Ok((scheme, host, port, credentials))
}

/// Read the body of a successful response into `cap`, mapping a body failure: the cap is the `OverflowError`,
/// anything else is a fetch failure carrying the reason.
fn read_capped(
    response: &mut reqwest::blocking::Response,
    cap: &mut BodyCap,
    kind: &Kind,
    fetch_failed: &dyn Fn(&str) -> ImageError,
) -> Result<Vec<u8>, ImageError> {
    response.copy_to(cap).map_err(|_| {
        if cap.overflow {
            fetch_failed(&format!("the {} is larger than {} MiB", kind.noun, kind.max_bytes >> 20))
        } else {
            fetch_failed("the body could not be read")
        }
    })?;
    Ok(std::mem::take(&mut cap.buf))
}

/// A URL a local client names: no pinning and no policy on the answer, but the same cap and the same deadline, and
/// a redirect is followed (`_read_local_url`).
fn read_local_url(source: &str, allowed: &ImageSources, kind: &Kind) -> Result<Vec<u8>, ImageError> {
    let client = reqwest::blocking::Client::builder()
        .redirect(reqwest::redirect::Policy::default())
        .no_proxy()
        .timeout(Duration::from_secs_f64(IMAGE_READ_S))
        .user_agent(USER_AGENT)
        .build()
        .map_err(|e| {
            local_failed(
                allowed,
                &format!("the {} URL could not be read", kind.noun),
                source,
                &e.to_string(),
            )
        })?;
    let mut response = client.get(source).send().map_err(|e| {
        if e.is_timeout() {
            timeout_refused(allowed, kind, source)
        } else {
            local_failed(
                allowed,
                &format!("the {} URL could not be read", kind.noun),
                source,
                &e.to_string(),
            )
        }
    })?;
    let status = response.status();
    if !status.is_success() {
        return Err(local_failed(
            allowed,
            &format!("the {} URL answered HTTP {}", kind.noun, status.as_u16()),
            source,
            "",
        ));
    }
    let mut cap = BodyCap {
        buf: Vec::new(),
        limit: kind.max_bytes,
        overflow: false,
    };
    let fetch_failed = |message: &str| {
        local_failed(allowed, message, source, if message.contains("larger than") { "" } else { "the body could not be read" })
    };
    read_capped(&mut response, &mut cap, kind, &fetch_failed)
}

/// A URL a remote request names: exactly an allowed host and port. A name must resolve to public addresses only,
/// and the connection is pinned to those; an IP literal the operator named is taken as written. No proxy, no
/// redirect (`_read_allowed_url`).
fn read_allowed_url(source: &str, allowed: &ImageSources, kind: &Kind) -> Result<Vec<u8>, ImageError> {
    let refused = || {
        refused(
            allowed,
            if !allowed.url_hosts.is_empty() {
                "and the URL's host and port are not among those allowed with --image-url-host"
            } else {
                "so an http(s) URL needs --image-url-host HOST on the server"
            },
            &format!("kind=url host={}", url_host_of(source)),
        )
    };
    // `_UNSAFE_URL`: a control character, a non-ASCII character, or a backslash.
    if source.chars().any(|c| c == '\\' || (c as u32) < 0x21 || (c as u32) > 0x7e) {
        return Err(refused());
    }
    let (scheme, host, port, credentials) = split_url(source).map_err(|_| refused())?;
    if credentials {
        return Err(refused());
    }
    let host = canonical_host(&host);
    let default = if scheme == "https" { 443 } else { 80 };
    let port = port.unwrap_or(default);
    if !allowed
        .url_hosts
        .iter()
        .any(|(h, p)| *h == host && p.unwrap_or(default) == port)
    {
        return Err(refused());
    }
    let host_detail = format!("host={}", shown(&host));
    let fetch_failed = |reason: &str| {
        failed(
            allowed,
            &format!("the {} URL could not be fetched", kind.noun),
            &format!("{host_detail} reason={}", shown(reason)),
        )
    };
    // The addresses to connect to: an IP literal is taken as written; a name must resolve to public addresses only.
    let addresses: Vec<SocketAddr> = if is_ip(&host) {
        match host.parse::<IpAddr>() {
            Ok(ip) => vec![SocketAddr::new(ip, port)],
            Err(_) => return Err(refused()),
        }
    } else {
        let resolved = (host.as_str(), port)
            .to_socket_addrs()
            .map_err(|e| fetch_failed(&e.to_string()))?;
        let mut addrs: Vec<SocketAddr> = Vec::new();
        for addr in resolved {
            if !addrs.contains(&addr) {
                addrs.push(addr);
            }
        }
        if addrs.is_empty() || !addrs.iter().all(|a| is_public_address(&a.ip().to_string())) {
            return Err(ImageError::Refused {
                message: format!(
                    "{POLICY}: the allowed host {} resolves to a non-public address; name the address itself in \
                     --image-url-host to allow it. {DATA_WORKS}",
                    shown(&host)
                ),
                log_line: format!(
                    "{POLICY}: peer={} host={} non-public",
                    shown(&allowed.peer),
                    shown(&host)
                ),
            });
        }
        addrs
    };
    let client = reqwest::blocking::Client::builder()
        .resolve_to_addrs(&host, &addresses)
        .redirect(reqwest::redirect::Policy::none())
        .no_proxy()
        .timeout(Duration::from_secs_f64(IMAGE_READ_S))
        .user_agent(USER_AGENT)
        .build()
        .map_err(|e| fetch_failed(&e.to_string()))?;
    let mut response = client.get(source).send().map_err(|e| {
        if e.is_timeout() {
            timeout_refused(allowed, kind, source)
        } else {
            fetch_failed(&e.to_string())
        }
    })?;
    let status = response.status();
    if status.is_redirection() {
        // With no redirect handler, every 3xx lands here.
        return Err(ImageError::Refused {
            message: format!(
                "{POLICY}: the {} URL redirected, and redirects are not followed for this client; name the final \
                 URL's host with --image-url-host on the server. {DATA_WORKS}",
                kind.noun
            ),
            log_line: format!(
                "{POLICY}: peer={} redirect={} host={}",
                shown(&allowed.peer),
                status.as_u16(),
                shown(&host)
            ),
        });
    }
    if !status.is_success() {
        return Err(failed(
            allowed,
            &format!("the {} URL answered HTTP {}", kind.noun, status.as_u16()),
            &host_detail,
        ));
    }
    let mut cap = BodyCap {
        buf: Vec::new(),
        limit: kind.max_bytes,
        overflow: false,
    };
    let fetch_failed_oversize = |message: &str| {
        let detail = if message.contains("larger than") {
            host_detail.clone()
        } else {
            format!("{host_detail} reason={}", shown("the body could not be read"))
        };
        failed(allowed, message, &detail)
    };
    read_capped(&mut response, &mut cap, kind, &fetch_failed_oversize)
}

// ------------------------------------------------------------------------------------------------ the one entry
/// One request image's (or, with `VIDEO`, video's) bytes, under the policy; no policy is the remote one with
/// nothing allowed.
pub fn load_image(
    source: &str,
    allowed: Option<&ImageSources>,
    kind: &Kind,
) -> Result<Vec<u8>, ImageError> {
    let default = ImageSources::default();
    let allowed = allowed.unwrap_or(&default);
    if source.is_empty() {
        return Err(ImageError::Value(kind.usage.to_string()));
    }
    let low: String = source.chars().take(32).collect::<String>().to_lowercase();
    if low.starts_with("data:") {
        return read_data(source, kind);
    }
    let deadline = Duration::from_secs_f64(IMAGE_READ_S);
    if low.starts_with("http://") || low.starts_with("https://") {
        let (owned_source, owned_allowed, owned_kind) =
            (source.to_string(), allowed.clone(), *kind);
        return bounded(
            move || {
                if owned_allowed.local {
                    read_local_url(&owned_source, &owned_allowed, &owned_kind)
                } else {
                    read_allowed_url(&owned_source, &owned_allowed, &owned_kind)
                }
            },
            allowed,
            source,
            kind,
            deadline,
        );
    }
    if scheme_re().is_match(&low) && !low.starts_with("file://") {
        return Err(ImageError::Value(kind.usage.to_string()));
    }
    let (owned_source, owned_allowed, owned_kind) =
        (source.to_string(), allowed.clone(), *kind);
    if allowed.local {
        bounded(
            move || read_local_file(&owned_source, &owned_allowed, &owned_kind),
            allowed,
            source,
            kind,
            deadline,
        )
    } else {
        bounded(
            move || read_allowed_file(&owned_source, &owned_allowed, cfg!(windows), &owned_kind),
            allowed,
            source,
            kind,
            deadline,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn local() -> ImageSources {
        ImageSources {
            local: true,
            why: "peer".to_string(),
            ..ImageSources::default()
        }
    }

    // ---------------------------------------------------------------- is_public_address
    #[test]
    fn public_addresses() {
        for ip in ["8.8.8.8", "93.184.216.34", "2606:4700:4700::1111", "2606:4700::1"] {
            assert!(is_public_address(ip), "{ip}");
        }
    }

    #[test]
    fn non_public_addresses() {
        for ip in [
            "127.0.0.1", "10.0.0.1", "172.16.0.1", "192.168.1.1", "169.254.169.254", "100.64.0.1",
            "100.127.255.255", "224.0.0.1", "239.255.255.250", "0.0.0.0", "240.0.0.1", "255.255.255.255",
            "192.0.2.1", "198.18.0.1", "::1", "::", "fe80::1", "fe80::1%eth0", "fc00::1", "fd00:ec2::254",
            "ff02::1", "2001:db8::1", "::ffff:127.0.0.1", "::ffff:10.0.0.1", "::ffff:169.254.169.254",
            "::ffff:8.8.8.8", "::7f00:1", "::808:808", "fec0::1", "fec0:ffff::1", "feff::1", "2002:808:808::",
            "3fff::1", "3fff:fff::1", "2001:1::1", "2001:3::1", "2001:4:112::1", "2001:20::1",
            "2001:0:4136:e378:8000:63bf:3fff:fdd2", "2620:4f:8000::1", "100::1", "5f00::1", "64:ff9b:1::1",
            "192.31.196.1", "192.52.193.1", "192.175.48.1", "192.88.99.1", "198.51.100.1", "203.0.113.1",
            "2606:4700::1%eth0", "64:ff9b::808:808", "64:ff9b::a9fe:a9fe", "64:ff9b::7f00:1", "2002:7f00:1::",
            "2002:a9fe:a9fe::", "not an ip", "",
        ] {
            assert!(!is_public_address(ip), "{ip}");
        }
    }

    // ---------------------------------------------------------------- parse_url_host / canonical_host
    #[test]
    fn url_host_entries() {
        assert_eq!(parse_url_host("Images.Example").unwrap(), ("images.example".into(), None));
        assert_eq!(parse_url_host("images.example:8443").unwrap(), ("images.example".into(), Some(8443)));
        assert_eq!(parse_url_host("10.0.0.5:81").unwrap(), ("10.0.0.5".into(), Some(81)));
        assert_eq!(parse_url_host("[2001:DB8::1]:81").unwrap(), ("2001:db8::1".into(), Some(81)));
        for bad in [
            "", "*", "*.example.com", ".example.com", "https://a.example", "a.example/x", "a.example:http",
            "a.example:0", "a.example:70000", "::1", "[::1", "[nope]", "a b", "user@a.example",
        ] {
            assert!(parse_url_host(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn canonical_host_leaves_names_alone() {
        assert_eq!(canonical_host("images.example"), "images.example");
        assert_eq!(canonical_host("10.0.0.5"), "10.0.0.5");
        assert_eq!(canonical_host("2001:DB8::1"), "2001:db8::1");
    }

    // ---------------------------------------------------------------- data: URLs
    #[test]
    fn data_urls_decode() {
        let png = b"\x89PNG\r\n\x1a\n fake png bytes";
        let b64 = STANDARD.encode(png);
        // Line-wrapped base64 is common.
        let line_wrapped: String = b64
            .as_bytes()
            .chunks(4)
            .map(|chunk| String::from_utf8_lossy(chunk).into_owned())
            .collect::<Vec<_>>()
            .join("\r\n");
        for source in [
            format!("data:image/png;base64,{b64}"),
            "DATA:image/png;BASE64,{b64}".replace("{b64}", &b64),
            format!("data:;base64,{b64}"),
            format!("data:image/png;base64,{line_wrapped}"),
            format!("data:image/png;charset=x;base64, {b64}"),
        ] {
            assert_eq!(load_image(&source, None, &IMAGE).unwrap(), png, "{source}");
        }
    }

    #[test]
    fn data_urls_invalid() {
        for (source, text) in [
            ("data:", "comma"),
            ("data:image/png;base64", "comma"),
            ("data:image/png;base64,", "empty"),
            ("data:image/png,AAAA", "must be base64"),
            ("data:,hello", "must be base64"),
            ("data:;base64,@@@@@", "not valid base64"),
            ("data:;base64,AAA", "not valid base64"),
            ("data:;base64,A", "not valid base64"),
            ("data:;base64,caf\u{e9}", "not valid base64"),
            ("data:;base64,a-_b", "not valid base64"),
            ("data:;base64,%41%41", "not valid base64"),
        ] {
            let err = load_image(source, Some(&local()), &IMAGE).unwrap_err();
            assert!(err.message().contains(text), "{source}: {}", err.message());
        }
    }

    #[test]
    fn data_url_oversize_is_refused_before_it_is_decoded() {
        let huge = "data:;base64,{}".replace("{}", &"A".repeat((IMAGE_MAX_BYTES + 2) / 3 * 4 + 4));
        let err = load_image(&huge, None, &IMAGE).unwrap_err();
        assert!(err.message().contains("larger than 32 MiB"), "{}", err.message());
    }

    #[test]
    fn data_url_exactly_the_cap() {
        let small = Kind {
            noun: "image",
            max_bytes: 6,
            usage: USAGE,
        };
        let ok = format!("data:;base64,{}", STANDARD.encode(b"123456"));
        assert_eq!(load_image(&ok, None, &small).unwrap(), b"123456");
        let over = format!("data:;base64,{}", STANDARD.encode(b"1234567"));
        assert!(load_image(&over, None, &small).unwrap_err().message().contains("larger than"));
    }

    // ---------------------------------------------------------------- Windows path forms
    #[test]
    fn windows_paths_refused() {
        for path in [
            "\\\\host\\share\\a.png", "//host/share/a.png", "\\\\?\\PhysicalDrive0", "\\\\?\\C:\\a.png",
            "\\??\\C:\\a.png", "\\\\.\\C:\\a.png", "\\/host\\share", "\\Windows\\win.ini", "/etc/passwd",
            "C:a.png", "C:", "a.png", "CON", "C:\\img\\CON", "C:\\img\\con.png", "C:\\img\\NUL",
            "C:\\img\\nul.tar.gz", "C:\\img\\AUX.jpg", "C:\\img\\PRN", "C:\\img\\COM1", "C:\\img\\com9.png",
            "C:\\img\\LPT1.png", "C:\\img\\COM\u{b9}", "C:\\img\\CONIN$", "C:\\img\\CONOUT$",
            "C:\\img\\a.png:stream", "C:\\img\\a.png::$DATA", "C:\\img\\a.png:stream:$DATA",
            "C:\\img\\d:x\\a.png", "C:\\img\\a.png.", "C:\\img\\a.png ", "C:\\img\\a.png...",
            "C:\\img\\dir \\a.png", "C:\\img\\a*.png", "C:\\img\\a?.png", "C:\\img\\a\u{1}.png",
            "1:\\img\\a.png", "C:\\img\\NUL .png",
        ] {
            assert!(windows_path_refused(path), "{path}");
        }
    }

    #[test]
    fn windows_paths_accepted() {
        for path in [
            "C:\\img\\a.png", "c:/img/a.png", "D:\\img\\sub dir\\a b.png", "C:\\img\\console.png",
            "C:\\img\\nullable.png", "C:\\img\\COM10.png", "C:\\img\\..\\img\\a.png",
        ] {
            assert!(!windows_path_refused(path), "{path}");
        }
    }

    #[test]
    fn file_url_paths_windows() {
        for (url, path) in [
            ("file:///C:/img/a.png", "C:/img/a.png"),
            ("file://C:/img/a.png", "C:/img/a.png"),
            ("file://C:\\img\\a.png", "C:\\img\\a.png"),
            ("file:///C:/a%20b.png", "C:/a b.png"),
            ("file://localhost/C:/a.png", "C:/a.png"),
            ("file:/C:/a.png", "C:/a.png"),
        ] {
            assert_eq!(file_url_path(url, true, false, true).unwrap(), path, "{url}");
        }
        for url in ["file://host/share/a.png", "file://1.2.3.4/a.png"] {
            assert!(
                file_url_path(url, true, false, true).unwrap_err().message().contains("another host"),
                "{url}"
            );
        }
    }

    #[test]
    fn file_url_paths_posix() {
        for (url, path) in [
            ("file:///tmp/a.png", "/tmp/a.png"),
            ("file:/tmp/a.png", "/tmp/a.png"),
            ("file://localhost/tmp/a.png", "/tmp/a.png"),
            ("file:///tmp/a%20b.png", "/tmp/a b.png"),
            ("file:///tmp/100%.png", "/tmp/100%.png"),
        ] {
            assert_eq!(file_url_path(url, false, false, true).unwrap(), path, "{url}");
        }
        for url in ["file://host/a.png", "file://C:/a.png"] {
            assert!(file_url_path(url, false, false, true).is_err(), "{url}");
        }
    }

    // ---------------------------------------------------------------- within / is_ip / shown
    #[test]
    fn within_checks_containment() {
        assert!(within("/a/b/c", "/a/b"));
        assert!(within("/a/b", "/a/b"));
        assert!(!within("/a/c", "/a/b"));
        assert!(!within("/ab", "/a"));
    }

    #[test]
    fn is_ip_detects_literals() {
        assert!(is_ip("8.8.8.8"));
        assert!(is_ip("2606:4700::1"));
        assert!(is_ip("fe80::1%eth0"));
        assert!(!is_ip("images.example"));
        assert!(!is_ip(""));
    }

    #[test]
    fn shown_is_one_safe_line() {
        assert_eq!(shown("abc"), "'abc'");
        assert_eq!(shown("a\nb"), "'a\\nb'");
        assert_eq!(shown("café"), "'caf\\xe9'");
        assert_eq!(shown(&"x".repeat(300)).chars().count(), 202); // quotes + 200 chars
    }

    // ---------------------------------------------------------------- local files
    #[test]
    fn local_file_reads_and_refuses() {
        let dir = std::env::temp_dir().join("basalt_image_source_test");
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("a.png");
        std::fs::write(&file, b"png bytes").unwrap();

        let bytes = load_image(file.to_str().unwrap(), Some(&local()), &IMAGE).unwrap();
        assert_eq!(bytes, b"png bytes");

        // A missing file names itself, for a local client.
        let missing = dir.join("nope.png");
        let err = load_image(missing.to_str().unwrap(), Some(&local()), &IMAGE).unwrap_err();
        assert!(err.message().contains("does not exist"), "{}", err.message());

        // A directory is not a regular file.
        let err = load_image(dir.to_str().unwrap(), Some(&local()), &IMAGE).unwrap_err();
        assert!(err.message().contains("not a regular file"), "{}", err.message());

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn allowed_file_needs_an_image_dir() {
        let dir = std::env::temp_dir().join("basalt_image_source_allowed");
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("a.png");
        std::fs::write(&file, b"remote png").unwrap();

        // No directory allowed: every path reads the same refusal.
        let remote = ImageSources::default();
        let err = load_image(file.to_str().unwrap(), Some(&remote), &IMAGE).unwrap_err();
        assert!(err.message().contains(POLICY), "{}", err.message());

        // With the directory allowed, the file reads.
        let allowed = ImageSources {
            dirs: vec![dir.to_str().unwrap().to_string()],
            ..ImageSources::default()
        };
        assert_eq!(
            load_image(file.to_str().unwrap(), Some(&allowed), &IMAGE).unwrap(),
            b"remote png"
        );

        // The directory itself is refused (real == root).
        let err = load_image(dir.to_str().unwrap(), Some(&allowed), &IMAGE).unwrap_err();
        assert!(err.message().contains(POLICY), "{}", err.message());

        std::fs::remove_dir_all(&dir).ok();
    }

    // ---------------------------------------------------------------- load_image dispatch
    #[test]
    fn other_schemes_stay_out() {
        // A real scheme that is not http(s) or file: is a usage error.
        for source in [
            "ftp://images.example/a.png",
            "gopher://images.example/",
            "dict://images.example/",
            "ldap://images.example/",
            "HTTPS+x://images.example/",
        ] {
            assert!(
                load_image(source, Some(&local()), &IMAGE).unwrap_err().message().contains("data: URL"),
                "{source}"
            );
        }
        // "jar:file:///..." has no `://` right after its scheme, so it is read as a path; a path that does not
        // exist is refused (ImageRefused stands in for the ValueError Python raises here).
        assert!(load_image("jar:file:///etc/passwd!/a", Some(&local()), &IMAGE).is_err());
        // A drive letter is a path, not a scheme.
        assert!(load_image("c://nope", Some(&local()), &IMAGE).unwrap_err().message().contains("does not exist"));
    }

    #[test]
    fn empty_source_is_a_usage_error() {
        let err = load_image("", None, &IMAGE).unwrap_err();
        assert!(err.message().contains("data: URL"), "{}", err.message());
    }

    // ---------------------------------------------------------------- split_url
    #[test]
    fn split_url_parses_authorities() {
        assert_eq!(
            split_url("http://Example.COM:8080/x").unwrap(),
            ("http".into(), "example.com".into(), Some(8080), false)
        );
        assert_eq!(
            split_url("https://example.com/x").unwrap(),
            ("https".into(), "example.com".into(), None, false)
        );
        assert_eq!(
            split_url("http://user:pass@example.com/x").unwrap(),
            ("http".into(), "example.com".into(), None, true)
        );
        assert_eq!(
            split_url("http://[2001:DB8::1]:81/x").unwrap(),
            ("http".into(), "2001:db8::1".into(), Some(81), false)
        );
        assert!(split_url("http://example.com:http/x").is_err());
        assert!(split_url("http://example.com:70000/x").is_err());
    }

    // ---------------------------------------------------------------- the HTTP client (against a one-shot server)
    /// A one-shot HTTP server on an ephemeral port: it answers the first request with `status_line` and `body`.
    fn spawn_http_server(status_line: &'static str, body: &'static [u8]) -> u16 {
        use std::io::Write as _;
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            let Ok((mut stream, _)) = listener.accept() else {
                return;
            };
            let mut request = Vec::new();
            let mut byte = [0u8; 1];
            loop {
                match stream.read(&mut byte) {
                    Ok(0) => break,
                    Ok(_) => {
                        request.push(byte[0]);
                        if request.ends_with(b"\r\n\r\n") || request.len() > 8192 {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
            let head = format!(
                "{status_line}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            let _ = stream.write_all(head.as_bytes());
            let _ = stream.write_all(body);
            let _ = stream.flush();
        });
        port
    }

    fn url_hosts(host: &str, port: u16) -> ImageSources {
        ImageSources {
            url_hosts: vec![(host.to_string(), Some(port))],
            ..ImageSources::default()
        }
    }

    #[test]
    fn allowed_url_fetches_an_allowed_host() {
        let body = b"remote png bytes";
        let port = spawn_http_server("HTTP/1.1 200 OK", body);
        let url = format!("http://127.0.0.1:{port}/a.png");
        let bytes = load_image(&url, Some(&url_hosts("127.0.0.1", port)), &IMAGE).unwrap();
        assert_eq!(bytes, body);
    }

    #[test]
    fn allowed_url_refuses_a_host_not_allowed() {
        let port = spawn_http_server("HTTP/1.1 200 OK", b"x");
        let url = format!("http://127.0.0.1:{port}/a.png");
        let allowed = ImageSources {
            url_hosts: vec![("other.example".to_string(), None)],
            ..ImageSources::default()
        };
        let err = load_image(&url, Some(&allowed), &IMAGE).unwrap_err();
        assert!(err.message().contains(POLICY), "{}", err.message());
    }

    #[test]
    fn allowed_url_refuses_credentials() {
        let port = spawn_http_server("HTTP/1.1 200 OK", b"x");
        let url = format!("http://user:pass@127.0.0.1:{port}/a.png");
        let err = load_image(&url, Some(&url_hosts("127.0.0.1", port)), &IMAGE).unwrap_err();
        assert!(err.message().contains(POLICY), "{}", err.message());
    }

    #[test]
    fn allowed_url_refuses_a_redirect() {
        let port = spawn_http_server("HTTP/1.1 302 Found", b"");
        let url = format!("http://127.0.0.1:{port}/a.png");
        let err = load_image(&url, Some(&url_hosts("127.0.0.1", port)), &IMAGE).unwrap_err();
        assert!(err.message().contains("redirected"), "{}", err.message());
    }

    #[test]
    fn allowed_url_answers_an_http_error() {
        let port = spawn_http_server("HTTP/1.1 404 Not Found", b"");
        let url = format!("http://127.0.0.1:{port}/a.png");
        let err = load_image(&url, Some(&url_hosts("127.0.0.1", port)), &IMAGE).unwrap_err();
        assert!(err.message().contains("answered HTTP 404"), "{}", err.message());
    }

    #[test]
    fn allowed_url_refuses_an_unsafe_url() {
        // A backslash and a non-ASCII character are both outside the URL's printable-ASCII range.
        let allowed = url_hosts("127.0.0.1", 80);
        for url in ["http://127.0.0.1/a\\b.png", "http://127.0.0.1/na\u{ef}ve.png"] {
            let err = load_image(url, Some(&allowed), &IMAGE).unwrap_err();
            assert!(err.message().contains(POLICY), "{url}: {}", err.message());
        }
    }

    #[test]
    fn local_url_fetches_an_allowed_host() {
        let body = b"local png bytes";
        let port = spawn_http_server("HTTP/1.1 200 OK", body);
        let url = format!("http://127.0.0.1:{port}/a.png");
        let bytes = load_image(&url, Some(&local()), &IMAGE).unwrap();
        assert_eq!(bytes, body);
    }

    // ---------------------------------------------------------------- bounded
    #[test]
    fn bounded_gives_a_read_its_deadline() {
        let allowed = local();
        // A read that answers in time returns its bytes.
        let quick =
            bounded(|| Ok(vec![1u8, 2u8, 3u8]), &allowed, "src", &IMAGE, Duration::from_secs(5))
                .unwrap();
        assert_eq!(quick, vec![1u8, 2u8, 3u8]);
        // A read that outlives the deadline is refused the way Python refuses it.
        let slow = bounded(
            || {
                std::thread::sleep(Duration::from_secs(2));
                Ok(vec![0u8])
            },
            &allowed,
            "'dead mount'",
            &IMAGE,
            Duration::from_millis(100),
        )
        .unwrap_err();
        assert!(slow.message().contains("did not answer within"), "{}", slow.message());
        // A read that fails on its own carries its own error, not the deadline's.
        let failed = bounded(
            || Err(ImageError::Value("no".to_string())),
            &allowed,
            "src",
            &IMAGE,
            Duration::from_secs(5),
        )
        .unwrap_err();
        assert_eq!(failed.message(), "no");
    }
}