#[allow(unused_imports)]
use super::*;

// ------------------------------------------------------------------------------------------------ limits
/// One image's bytes, from any source.
pub const IMAGE_MAX_BYTES: usize = 32 << 20;
/// One video's bytes, from any source (a minute of 4K is 300-400 MB).
pub const VIDEO_MAX_BYTES: usize = 1 << 30;
/// One source's whole read, name lookup and connect included.
pub const IMAGE_READ_S: f64 = 60.0;
pub(super) const USER_AGENT: &str = "local-server";
pub(super) const USAGE: &str = "an image must be a data: URL, an http(s) URL or a local file path";
pub(super) const POLICY: &str = "image source refused by server policy";
pub(super) const DATA_WORKS: &str = "A data: URL always works.";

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

pub(super) fn ascii_repr(s: &str) -> String {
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
pub(super) fn why_text(why: &str) -> &'static str {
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
pub(super) fn scheme_re() -> &'static Regex {
    // `.match` in Python: anchored at the start, and two letters at least (`c://x` is a drive, not a scheme).
    static RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\A[a-z][a-z0-9+.-]+://").unwrap());
    &RE
}

pub(super) fn entry_re() -> &'static Regex {
    static RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"\A(\[[0-9a-f:.]+\]|[a-z0-9._-]+)(?::([0-9]{1,5}))?\z").unwrap());
    &RE
}

pub(super) fn drive_re() -> &'static Regex {
    static RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\A[A-Za-z]:[\\/]").unwrap());
    &RE
}

pub(super) fn slash_drive_re() -> &'static Regex {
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
pub(super) fn canonical_host(host: &str) -> String {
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
pub(super) fn v4_net(spec: &str) -> (u32, u32) {
    let (addr, bits) = spec.split_once('/').expect("a CIDR spec has a /bits");
    let ip: Ipv4Addr = addr.parse().expect("a valid IPv4 address");
    (u32::from(ip), bits.parse().expect("a valid prefix"))
}

pub(super) fn v6_net(spec: &str) -> (u128, u32) {
    let (addr, bits) = spec.split_once('/').expect("a CIDR spec has a /bits");
    let ip: Ipv6Addr = addr.parse().expect("a valid IPv6 address");
    (u128::from(ip), bits.parse().expect("a valid prefix"))
}

pub(super) fn v4_not_public() -> &'static [(u32, u32)] {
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

pub(super) fn v6_unicast() -> (u128, u32) {
    static NET: LazyLock<(u128, u32)> = LazyLock::new(|| v6_net("2000::/3"));
    *NET
}

pub(super) fn v6_not_public() -> &'static [(u128, u32)] {
    static TABLE: LazyLock<Vec<(u128, u32)>> = LazyLock::new(|| {
        ["2001::/23", "2001:db8::/32", "2002::/16", "2620:4f:8000::/48", "3fff::/20"]
            .iter()
            .map(|s| v6_net(s))
            .collect()
    });
    &TABLE
}

pub(super) fn in_v4(ip: Ipv4Addr, net: &(u32, u32)) -> bool {
    let (network, bits) = *net;
    let ip = u32::from(ip);
    if bits == 0 {
        return true;
    }
    let mask = !0u32 << (32 - bits);
    ip & mask == network & mask
}

pub(super) fn in_v6(ip: Ipv6Addr, net: &(u128, u32)) -> bool {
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
pub(super) fn expanduser(path: &str) -> String {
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
pub(super) fn refused(allowed: &ImageSources, what: &str, detail: &str) -> ImageError {
    let why = why_text(&allowed.why);
    ImageError::Refused {
        message: format!("{POLICY}: {why}, {what}. {DATA_WORKS}"),
        log_line: format!("{POLICY}: peer={} why={} {}", shown(&allowed.peer), allowed.why, detail)
            .trim_end()
            .to_string(),
    }
}

pub(super) fn failed(allowed: &ImageSources, message: &str, detail: &str) -> ImageError {
    ImageError::Refused {
        message: message.to_string(),
        log_line: format!("{message}: peer={} {}", shown(&allowed.peer), detail)
            .trim_end()
            .to_string(),
    }
}

/// A local client's specific error: it names the source and the reason. The log, which other clients may read,
/// does not.
pub(super) fn local_failed(allowed: &ImageSources, message: &str, source: &str, reason: &str) -> ImageError {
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
pub(super) fn url_host_of(source: &str) -> String {
    match url_hostname(source) {
        Some(host) => shown(&host),
        None => "''".to_string(),
    }
}

/// A minimal `urllib.parse.urlsplit(source).hostname`: lower-cased, without credentials or port.
pub(super) fn url_hostname(source: &str) -> Option<String> {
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

