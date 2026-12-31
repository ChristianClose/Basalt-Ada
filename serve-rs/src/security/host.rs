#[allow(unused_imports)]
use super::*;

pub const LOOPBACK_NAMES: [&str; 3] = ["localhost", "127.0.0.1", "::1"];

/// Proxies announce themselves with these; ordinary clients send none of them.
pub const FORWARDING_HEADERS: [&str; 16] = [
    "forwarded", "via", "x-real-ip", "x-client-ip", "client-ip", "true-client-ip", "x-cluster-client-ip",
    "cf-connecting-ip", "fastly-client-ip", "x-originating-ip", "x-remote-ip", "x-remote-addr", "x-host",
    "x-proxyuser-ip", "wl-proxy-client-ip", "proxy-connection",
];
pub const FORWARDING_PREFIXES: [&str; 8] = [
    "x-forwarded-", "x-original-", "x-envoy-", "x-amzn-", "x-azure-", "x-appengine-", "cf-", "tailscale-",
];

/// True when the server listens beyond this PC without an API key.
pub fn exposed_without_key(host: &str, api_key: &str) -> bool {
    !LOOPBACK_NAMES.contains(&host) && api_key.is_empty()
}

/// The key as a client can send it. An HTTP header loses the spaces and line ends around its value, so a key
/// kept with them would match no request. A value that is only such characters raises: it never means "no key".
pub fn api_key_of(value: Option<&Value>) -> Result<String, String> {
    let key = match value {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Number(n)) => n.to_string(),
        Some(Value::Bool(b)) => if *b { "True".to_string() } else { "False".to_string() },
        Some(other) => other.to_string(), // Python's str(value) for anything else the config holds
    };
    if !key.is_empty() && key.trim().is_empty() {
        return Err("an API key was given but it is empty".to_string());
    }
    Ok(key.trim().to_string())
}

/// The C library's gethostname, declared directly to keep the footprint small (as `lifeline.rs` does).
#[cfg(unix)]
mod libc {
    extern "C" {
        pub fn gethostname(name: *mut std::os::raw::c_char, len: usize) -> std::os::raw::c_int;
    }
}

/// This PC's name (Python's `socket.gethostname()`); "" when it cannot be read.
#[cfg(unix)]
pub fn pc_name() -> String {
    let mut buf = [0u8; 256];
    // Python's buffer limit is irrelevant here: a truncated name is still this PC's name.
    let rc = unsafe { libc::gethostname(buf.as_mut_ptr() as *mut std::os::raw::c_char, buf.len()) };
    if rc != 0 {
        return String::new();
    }
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

#[cfg(not(unix))]
pub fn pc_name() -> String {
    std::env::var("COMPUTERNAME")
        .or_else(|_| std::env::var("HOSTNAME"))
        .unwrap_or_default()
}

/// The key in the first line of `path`. A file that cannot be read, or whose first line holds no key, raises:
/// it never means "no key".
pub fn api_key_from_file(path: &str) -> Result<String, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("--api-key-file {}: {}", path, e))?;
    let text = String::from_utf8(bytes).map_err(|e| format!("--api-key-file {}: {}", path, e))?;
    // encoding="utf-8-sig": the BOM, when present, is not part of the key.
    let text = text.strip_prefix('\u{feff}').unwrap_or(&text).to_string();
    // f.readline(): the first line, its line end included.
    let line = match text.find('\n') {
        Some(i) => &text[..=i],
        None => &text[..],
    };
    if line.trim().is_empty() {
        return Err(format!("--api-key-file {}: no key in its first line", path));
    }
    Ok(line.to_string())
}

/// `given` is a header's value as the HTTP layer read it — each byte one character in Python, the raw bytes
/// here. A key with characters outside ASCII arrives as UTF-8 from most clients and as Latin-1 from some; the
/// right key passes in both forms. Constant-time.
pub fn key_matches(given: &[u8], key: &str) -> bool {
    let mut ok = compare_digest(given, key.as_bytes());
    // The key's Latin-1 form, when its characters fit a byte (Python's UnicodeEncodeError -> pass).
    if key.chars().all(|c| (c as u32) <= 0xff) {
        let latin1: Vec<u8> = key.chars().map(|c| c as u8).collect();
        ok |= compare_digest(given, &latin1);
    }
    ok
}

/// Python's `hmac.compare_digest` over bytes: equal lengths and equal content, without an early exit on the
/// first differing byte.
pub(super) fn compare_digest(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

/// This PC's non-loopback, non-link-local IPv4 addresses.
pub fn lan_addresses() -> Vec<String> {
    let mut first: Option<String> = None;
    // Default-route address; a UDP connect sends nothing.
    if let Ok(socket) = std::net::UdpSocket::bind("0.0.0.0:0") {
        if socket.connect("10.255.255.255:1").is_ok() {
            if let Ok(addr) = socket.local_addr() {
                if let IpAddr::V4(v4) = addr.ip() {
                    first = Some(v4.to_string());
                }
            }
        }
    }
    let mut ips: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    let name = pc_name();
    if !name.is_empty() {
        if let Ok(addrs) = (name.as_str(), 0u16).to_socket_addrs() {
            for addr in addrs {
                if let IpAddr::V4(v4) = addr.ip() {
                    ips.insert(v4.to_string());
                }
            }
        }
    }
    let ok = |ip: &str| !ip.is_empty() && !ip.starts_with("127.") && !ip.starts_with("169.254.") && !ip.starts_with("0.");
    let mut out: Vec<String> = Vec::new();
    if let Some(f) = &first {
        if ok(f) {
            out.push(f.clone());
        }
    }
    out.extend(ips.iter().filter(|ip| ok(ip) && Some(*ip) != first.as_ref()).cloned());
    out
}

pub(super) fn ascii_digits(text: &str) -> bool {
    // Python's `text.isascii() and text.isdigit()`: the ASCII digits only.
    !text.is_empty() && text.bytes().all(|b| b.is_ascii_digit())
}

/// Parse host[:port] into (lowercase host, explicit port or None); ("", None) when malformed.
pub(super) fn split_host_port(value: Option<&str>) -> (String, Option<String>) {
    let v = value.unwrap_or("").trim().to_lowercase();
    if let Some(after_open) = v.strip_prefix('[') {
        let (name, rest) = match after_open.split_once(']') {
            Some(pair) => pair,
            None => return (String::new(), None),
        };
        if name.is_empty() {
            return (String::new(), None);
        }
        if rest.is_empty() {
            return (name.to_string(), None);
        }
        if let Some(port) = rest.strip_prefix(':') {
            if ascii_digits(port) {
                return (name.to_string(), Some(port.to_string()));
            }
        }
        return (String::new(), None);
    }
    let mut port: Option<String> = None;
    let mut v = v;
    if v.matches(':').count() == 1 {
        let (host_part, port_s) = v.split_once(':').expect("one colon found above");
        if !ascii_digits(port_s) {
            return (String::new(), None);
        }
        let host_part = host_part.to_string();
        port = Some(port_s.to_string());
        v = host_part;
    } else if v.contains(':') {
        return (v.to_string(), None); // a bare IPv6 address
    }
    let v = v.trim_end_matches('.');
    if !v.is_empty() && v.chars().all(|c| c.is_alphanumeric() || "-._".contains(c)) {
        (v.to_string(), port)
    } else {
        (String::new(), None)
    }
}

/// The lowercase name of a Host header or origin host[:port] ("[::1]:8095" -> "::1"); "" when malformed.
pub fn host_name(value: Option<&str>) -> String {
    split_host_port(value).0
}

pub fn is_ip(name: &str) -> bool {
    name.parse::<IpAddr>().is_ok()
}

/// Format a bind host for an http:// URL: map wildcard addresses to loopback and bracket IPv6 literals.
pub fn url_host(host: &str) -> String {
    let here = if host == "0.0.0.0" || host.is_empty() || host == "::" { "127.0.0.1" } else { host };
    if here.contains(':') && !(here.starts_with('[') && here.ends_with(']')) {
        format!("[{}]", here)
    } else {
        here.to_string()
    }
}

/// `name` is one of `names`, or below an entry that starts with a dot (".example.com").
pub(super) fn name_in(name: &str, names: &[String]) -> bool {
    names.iter().any(|n| n == name)
        || names
            .iter()
            .any(|n| n.starts_with('.') && (name.ends_with(n.as_str()) || name == &n[1..]))
}

/// Python's `{value!r}` for a string: quoted with single quotes.
pub(super) fn py_repr_str(value: &str) -> String {
    format!("'{}'", value)
}

/// The --allowed-host names: host names, "*" or ".example.com" (it and below). Scheme, port and path are
/// dropped; a bad entry raises.
pub fn allowed_hosts_of(value: Option<&Value>) -> Result<Vec<String>, String> {
    let expected = "allowed_hosts: expected a host name or a list of them".to_string();
    let items: Vec<Value> = match value {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(s)) if s.is_empty() => Vec::new(),
        Some(Value::String(s)) => vec![Value::String(s.clone())],
        Some(Value::Array(a)) => a.clone(),
        Some(_) => return Err(expected), // Python's `not isinstance(items, list)`
    };
    let mut out: Vec<String> = Vec::new();
    for raw in &items {
        let raw_s = raw.as_str().ok_or_else(|| expected.clone())?; // Python's `all(isinstance(x, str))`
        let mut x = raw_s.trim().to_lowercase();
        if x == "*" {
            out.push(x);
            continue;
        }
        // Scheme, port and path dropped (Python's split("://", 1)[-1].split("/", 1)[0]).
        if let Some((_, after)) = x.split_once("://") {
            x = after.to_string();
        }
        if let Some((before, _)) = x.split_once('/') {
            x = before.to_string();
        }
        let dot = x.starts_with('.');
        let name = host_name(Some(if dot { &x[1..] } else { &x }));
        if name.is_empty() {
            return Err(format!("allowed_hosts: {} is not a host name", py_repr_str(raw_s)));
        }
        out.push(if dot { format!(".{}", name) } else { name });
    }
    // list(dict.fromkeys(out)): deduplicated, first occurrence kept.
    let mut seen: HashSet<String> = HashSet::new();
    out.retain(|x| seen.insert(x.clone()));
    Ok(out)
}

/// Every non-IP name this server answers to: localhost, the bind address, allowed hosts, trusted origins' hosts
/// and, when listening beyond this PC, its name and LAN addresses (the Origin check trusts no IP).
pub fn host_names_for(bind_host: &str, allowed_hosts: &[String], trusted_origins: &[String]) -> HashSet<String> {
    host_names_on(&pc_name().to_lowercase(), &lan_addresses(), bind_host, allowed_hosts, trusted_origins)
}

/// `host_names_for` with the PC name and LAN addresses handed in (the seam Python's tests mock).
pub fn host_names_on(
    pc: &str,
    lan: &[String],
    bind_host: &str,
    allowed_hosts: &[String],
    trusted_origins: &[String],
) -> HashSet<String> {
    let mut names: HashSet<String> = LOOPBACK_NAMES.iter().map(|n| n.to_string()).collect();
    let bind = host_name(Some(bind_host));
    if !bind.is_empty() && bind != "0.0.0.0" && bind != "::" {
        names.insert(bind.clone());
    }
    if !LOOPBACK_NAMES.contains(&bind.as_str()) {
        names.insert(pc.to_string());
        names.insert(format!("{}.local", pc));
        names.insert("host.docker.internal".to_string());
        names.extend(lan.iter().cloned());
    }
    names.extend(allowed_hosts.iter().filter(|x| x.as_str() != "*").cloned());
    for origin in trusted_origins {
        let after = origin.split_once("://").map_or(origin.as_str(), |(_, a)| a);
        let name = host_name(Some(after));
        if !name.is_empty() {
            names.insert(name);
        }
    }
    names
}

/// DNS-rebinding check: only known names pass, since a rebinding page carries its own site's name in Host.
/// IPs, "*.localhost" and a missing Host (browsers always send one) pass too.
pub fn host_allowed(host: Option<&str>, names: &[String], any_host: bool) -> bool {
    if any_host || host.unwrap_or("").trim().is_empty() {
        return true;
    }
    let name = host_name(host);
    !name.is_empty()
        && (is_ip(&name) || name == "localhost" || name.ends_with(".localhost") || name_in(&name, names))
}

/// Whether an Origin may use the model without an API key: this server's own page, a known name on any port,
/// or a listed origin. Unlike the Host check no IP passes on trust, and "null" fails (any site can send it);
/// non-http(s) schemes pass since no web site can send them.
pub fn origin_allowed(origin: Option<&str>, host: Option<&str>, names: &[String], origins: &[String]) -> bool {
    let origin = origin.unwrap_or("").trim().trim_end_matches('/').to_string();
    let origin_low = origin.to_lowercase();
    // "*": every page; an exact listed origin (trimmed and lowercased like the request's) matches too.
    if origins
        .iter()
        .any(|o| o == "*" || origin_low == o.trim().trim_end_matches('/').to_lowercase())
    {
        return true;
    }
    let (scheme, rest) = match origin_low.split_once("://") {
        Some(pair) => pair,
        None => return false,
    };
    if scheme.is_empty() {
        return false;
    }
    if scheme != "http" && scheme != "https" {
        return true;
    }
    let host_s = host.unwrap_or("");
    if !host_s.is_empty() && rest == host_s.trim().to_lowercase() {
        return true;
    }
    let name = host_name(Some(rest));
    !name.is_empty()
        && (LOOPBACK_NAMES.contains(&name.as_str()) || name.ends_with(".localhost") || name_in(&name, names))
}

/// The CSP that lets only this server's own origin, pages on this PC and the trusted origins frame a page of it;
/// any other site's page is refused, so its visitor cannot be made to click the page's controls (clickjacking).
pub fn frame_ancestors(trusted_origins: &[String]) -> String {
    let mut parts: Vec<String> = vec!["'self'".to_string()];
    for scheme in ["http", "https"] {
        for name in ["localhost", "127.0.0.1"] {
            parts.push(format!("{}://{}:*", scheme, name));
        }
    }
    parts.extend(trusted_origins.iter().map(|o| o.trim().trim_end_matches('/').to_string()));
    format!("frame-ancestors {}", parts.join(" "))
}

/// Whether `origin` is this server's page on its own listener at `port` (split ports): http(s), that port
/// (80/443 may be omitted), and the name the request came to (`host`, its Host header), a loopback name or a name
/// this server answers to.
pub fn page_origin(origin: Option<&str>, host: Option<&str>, names: &[String], port: i64) -> bool {
    let o = origin.unwrap_or("").trim().trim_end_matches('/').to_lowercase();
    let (scheme, rest) = match o.split_once("://") {
        Some(pair) => pair,
        None => return false,
    };
    if (scheme != "http" && scheme != "https") || scheme.is_empty() {
        return false;
    }
    let (name, origin_port) = split_host_port(Some(rest));
    // An IPv6 literal in an Origin URL must be bracketed.
    if name.is_empty() || (name.contains(':') && !rest.starts_with('[')) {
        return false;
    }
    let origin_port = origin_port.unwrap_or_else(|| if scheme == "https" { "443" } else { "80" }.to_string());
    if origin_port != port.to_string() {
        return false;
    }
    let request_name = host_name(host);
    name == request_name
        || LOOPBACK_NAMES.contains(&name.as_str())
        || name.ends_with(".localhost")
        || name_in(&name, names)
}
