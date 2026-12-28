//! Host and origin checks, the allowed names, and the exposure test for a server without an API key.
//!
//! Faithful Rust port of `serve/security.py`. Python's tests are the authority; the mirrors:
//! - `test_security.py::HostNames` -> `host_name`/`allowed_hosts_of`/`host_names_for`
//! - `test_security.py::HostCheck`/`OriginCheck`/`PageOrigin` -> `host_allowed`/`origin_allowed`/`page_origin`
//! - `test_image_sources.py::PeerClasses` -> `loopback_peer`/`peer_of`/`remote_reason`
//! - `test_security.py::ApiKeyForms` -> `api_key_of`/`api_key_from_file`/`key_matches`
//! - `test_config.py::test_exposed_without_key` -> `exposed_without_key`
//!
//! Python's `http.server` hands handlers an `email.message.Message`; Rust's HTTP layer has `HeaderMap`.
//! The `HttpHeaders` trait is the seam: `keys`/`get_all`/`has_defects`/`has_payload` mirror the three
//! probes the checks make (`defects` = the parser dropped whatever follows a malformed line; `get_payload`
//! = a body the parser folded into the header block). The handler port implements it over its own headers.
//!
//! Deviations from Python, all documented at the site:
//! - `client_address` is `Option<&str>` (the peer's address as text): Python's tuple indexing and its
//!   TypeError/IndexError/KeyError guards collapse to the None case. Python's `([None],)` artifact —
//!   `str(None)` == "None" — has no Rust counterpart.
//! - `gethostname` is declared as a C call, as `lifeline.rs` declares the others; a failing or truncated
//!   call answers "" (Python's OSError path skips the name).
//! - Python's `ipaddress` rejects IPv4 octets with leading zeros; `std`'s parser accepts them. Both
//!   reject short forms ("127.1") and zones behave alike.
//! - Python's `str(value)` in `api_key_of` stringifies anything; here a `serde_json::Value` covers the
//!   config's str/number/bool shapes (`True`/`False` for bools, matching Python).
//! - `api_key_from_file` returns the first line with its raw line ending; Python's universal newlines
//!   would translate "\r\n"/"\r" to "\n". Every consumer passes the line through `api_key_of`, which
//!   strips, so the observable behaviour is the same.
#![allow(dead_code)] // staged module: the handler (p4-handler) that calls these is not ported yet.

use std::collections::HashSet;
use std::net::{IpAddr, Ipv4Addr, ToSocketAddrs};

use serde_json::Value;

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
mod libc {
    extern "C" {
        pub fn gethostname(name: *mut std::os::raw::c_char, len: usize) -> std::os::raw::c_int;
    }
}

/// This PC's name (Python's `socket.gethostname()`); "" when it cannot be read.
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
fn compare_digest(a: &[u8], b: &[u8]) -> bool {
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

fn ascii_digits(text: &str) -> bool {
    // Python's `text.isascii() and text.isdigit()`: the ASCII digits only.
    !text.is_empty() && text.bytes().all(|b| b.is_ascii_digit())
}

/// Parse host[:port] into (lowercase host, explicit port or None); ("", None) when malformed.
fn split_host_port(value: Option<&str>) -> (String, Option<String>) {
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
fn name_in(name: &str, names: &[String]) -> bool {
    names.iter().any(|n| n == name)
        || names
            .iter()
            .any(|n| n.starts_with('.') && (name.ends_with(n.as_str()) || name == &n[1..]))
}

/// Python's `{value!r}` for a string: quoted with single quotes.
fn py_repr_str(value: &str) -> String {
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

/// The request headers as the security checks read them (Python's `email.message.Message`): the names, the
/// values of one name (case-insensitively, like `Message.get_all`), whether the parser dropped a malformed
/// line, and whether a body was folded into the header block.
pub trait HttpHeaders {
    fn keys(&self) -> Vec<String>;
    fn get_all(&self, name: &str) -> Vec<String>;
    fn has_defects(&self) -> bool;
    fn has_payload(&self) -> bool;
}

/// An `HttpHeaders` view of axum's `HeaderMap` — the handler port's implementation over its own
/// headers (this module's docs ask for exactly that). Both probes answer false: hyper rejects a
/// malformed header line before a handler ever sees the request (Python's `defects` guards
/// http.server's lenient parser, which drops whatever follows such a line), and the body rides
/// separately from the headers here, never folded into them (Python's `get_payload` probe).
pub struct AxumHeaders<'a>(pub &'a axum::http::HeaderMap);

impl HttpHeaders for AxumHeaders<'_> {
    fn keys(&self) -> Vec<String> {
        self.0.keys().map(|name| name.as_str().to_string()).collect()
    }
    fn get_all(&self, name: &str) -> Vec<String> {
        self.0
            .get_all(name)
            .into_iter()
            .filter_map(|value| value.to_str().ok().map(str::to_string))
            .collect()
    }
    fn has_defects(&self) -> bool {
        false
    }
    fn has_payload(&self) -> bool {
        false
    }
}

/// The socket peer's address as text; "" when there is none (Python's `client_address[0]`).
pub fn peer_of(client_address: Option<&str>) -> String {
    client_address.unwrap_or("").to_string()
}

/// An IPv4-mapped address's IPv4 half (Python's `ip.ipv4_mapped or ip`); anything else, itself.
fn ipv4_mapped_or_self(ip: IpAddr) -> IpAddr {
    if let IpAddr::V6(v6) = ip {
        let octets = v6.octets();
        if octets[..10].iter().all(|&b| b == 0) && octets[10] == 0xff && octets[11] == 0xff {
            return IpAddr::V4(Ipv4Addr::new(octets[12], octets[13], octets[14], octets[15]));
        }
    }
    ip
}

/// 127.0.0.0/8, ::1 or an IPv4-mapped ::ffff:127.x; anything else, this machine's LAN address too, is not.
pub fn loopback_peer(address: &str) -> bool {
    match address.parse::<IpAddr>() {
        Ok(ip) => ipv4_mapped_or_self(ip).is_loopback(),
        Err(_) => false,
    }
}

/// A Host value only a client of this machine sends. Any other name fails, which also covers a rebinding page.
fn loopback_host(host: Option<&str>) -> bool {
    let name = host_name(host);
    name == "localhost" || loopback_peer(&name) || name == "0.0.0.0" || name == "::"
}

/// An address of a private network, IPv4-mapped too; loopback is not one. Not 100.64.0.0/10, which a provider
/// or a VPN shares out.
pub fn private_peer(address: &str) -> bool {
    let ip = match address.parse::<IpAddr>() {
        Ok(ip) => ipv4_mapped_or_self(ip),
        Err(_) => return false,
    };
    match ip {
        IpAddr::V4(v4) => {
            let o = v4.octets();
            o[0] == 10
                || (o[0] == 172 && (16..=31).contains(&o[1]))
                || (o[0] == 192 && o[1] == 168)
                || (o[0] == 169 && o[1] == 254)
        }
        IpAddr::V6(v6) => {
            let o = v6.octets();
            (o[0] & 0xfe) == 0xfc // fc00::/7
                || (o[0] == 0xfe && (o[1] & 0xc0) == 0x80) // fe80::/10
        }
    }
}

/// "" when nothing in the headers says a proxy sent the request on, else why not. Unparsable headers count too:
/// the parser drops whatever follows a malformed line, which can hide a proxy's own.
pub fn passed_on(headers: Option<&dyn HttpHeaders>) -> String {
    let Some(headers) = headers else { return "headers".to_string() };
    if headers.has_defects() || headers.has_payload() {
        return "headers".to_string();
    }
    let names: Vec<String> = headers.keys().iter().map(|k| k.to_lowercase().replace('_', "-")).collect();
    if names
        .iter()
        .any(|n| FORWARDING_HEADERS.contains(&n.as_str()) || FORWARDING_PREFIXES.iter().any(|p| n.starts_with(p)))
    {
        return "forwarded".to_string();
    }
    String::new()
}

/// "" when a request comes from this machine, page or program, else why not. Only the socket peer can make a
/// request local; headers can only make it remote: a proxy's (`passed_on`) or a Host that is not a loopback name.
pub fn elsewhere(client_address: Option<&str>, headers: Option<&dyn HttpHeaders>) -> String {
    let peer = peer_of(client_address);
    if peer.is_empty() {
        return "no-peer".to_string();
    }
    if !loopback_peer(&peer) {
        return "peer".to_string();
    }
    let why = passed_on(headers);
    if !why.is_empty() {
        return why;
    }
    // Python reaches here only with headers present (passed_on answers "headers" for None); an absent one
    // reads as no Host header at all.
    let hosts: Vec<String> = headers.map_or(Vec::new(), |h| h.get_all("Host"));
    if hosts.len() != 1 || !loopback_host(Some(&hosts[0])) {
        return "host".to_string();
    }
    String::new()
}

/// "" when a request is provably from a program of this machine, else why not: `elsewhere`, any Origin or a
/// Fetch Metadata value other than `none`, which a desktop app's main process sends. No web page counts as
/// local, the server's own neither.
pub fn remote_reason(client_address: Option<&str>, headers: Option<&dyn HttpHeaders>) -> String {
    let why = elsewhere(client_address, headers);
    if !why.is_empty() {
        return why;
    }
    let origins: Vec<String> = headers.map_or(Vec::new(), |h| h.get_all("Origin"));
    let fetch_site: Vec<String> = headers.map_or(Vec::new(), |h| h.get_all("Sec-Fetch-Site"));
    if !origins.is_empty() || fetch_site.iter().any(|v| v.trim().to_lowercase() != "none") {
        return "origin".to_string();
    }
    String::new()
}

/// Whether a request is a script's of the page this server itself served: its one Origin is http(s) on exactly
/// the address in its one Host header, and a browser that says where the request comes from says the same
/// origin. Neither --cors-origin nor --allowed-host widens it, and a request without an Origin is not a page's.
pub fn own_page(headers: Option<&dyn HttpHeaders>) -> bool {
    let Some(headers) = headers else { return false };
    let origins = headers.get_all("Origin");
    let hosts = headers.get_all("Host");
    if origins.len() != 1 || hosts.len() != 1 {
        return false;
    }
    let origin_low = origins[0].trim().to_lowercase();
    let (scheme, rest) = match origin_low.split_once("://") {
        Some(pair) => pair,
        None => return false,
    };
    !scheme.is_empty()
        && (scheme == "http" || scheme == "https")
        && !rest.is_empty()
        && rest == hosts[0].trim().to_lowercase()
        && headers
            .get_all("Sec-Fetch-Site")
            .iter()
            .all(|v| v.trim().to_lowercase() == "same-origin")
}

/// Whether a request comes straight from a private network, under an IP address or a name this server answers to
/// (`names`, `host_names_for`). The names count even where --allowed-host * turned the Host check off: a site's
/// page that points its own name here (DNS rebinding) is its own origin, and only the name gives it away.
pub fn on_private_network(client_address: Option<&str>, headers: Option<&dyn HttpHeaders>, names: &[String]) -> bool {
    let hosts: Vec<String> = headers.map_or(Vec::new(), |h| h.get_all("Host"));
    private_peer(&peer_of(client_address))
        && passed_on(headers).is_empty()
        && hosts.len() == 1
        && !hosts[0].trim().is_empty()
        && host_allowed(Some(&hosts[0]), names, false)
}

/// Whether a client that passed the API key check may change the config file: whoever has the key and, where
/// there is none, only this machine and its private network.
pub fn may_edit(client_address: Option<&str>, headers: Option<&dyn HttpHeaders>, api_key: &str, names: &[String]) -> bool {
    !api_key.is_empty() || elsewhere(client_address, headers).is_empty() || on_private_network(client_address, headers, names)
}

/// `may_edit`, for a request that changes something: only from the server's own page.
pub fn may_save(client_address: Option<&str>, headers: Option<&dyn HttpHeaders>, api_key: &str, names: &[String]) -> bool {
    own_page(headers) && may_edit(client_address, headers, api_key, names)
}

/// Whether a request is from the server's own page in a browser on this machine, key or not.
pub fn on_this_machine(client_address: Option<&str>, headers: Option<&dyn HttpHeaders>) -> bool {
    own_page(headers) && elsewhere(client_address, headers).is_empty()
}

/// An origin or list of origins (scheme://host[:port], no path); "*" only when `wildcard`; a bad entry raises.
pub fn origins_of(value: Option<&Value>, key: &str, wildcard: bool) -> Result<Vec<String>, String> {
    let expected = format!("[server] error: {}: expected an origin or a list of origins", key);
    let empty = match value {
        None | Some(Value::Null) => true,
        Some(Value::String(s)) => s.is_empty(),
        Some(Value::Array(a)) => a.is_empty(),
        Some(_) => false,
    };
    if empty {
        return Ok(Vec::new());
    }
    let items: Vec<Value> = match value {
        Some(Value::String(s)) => vec![Value::String(s.clone())],
        Some(Value::Array(a)) => a.clone(),
        // None/Null/empty answered above; a bool or a number is neither an origin nor a list of them.
        _ => return Err(expected),
    };
    let mut out: Vec<String> = Vec::new();
    for item in &items {
        let x0 = item.as_str().ok_or_else(|| expected.clone())?;
        let x = x0.trim().trim_end_matches('/').to_string();
        if x == "*" && wildcard {
            out.push(x);
            continue;
        }
        let (scheme, rest) = match x.split_once("://") {
            Some(pair) => pair,
            None => {
                return Err(format!(
                    "[server] error: {}: {} is not an origin like https://chat.example.com{}",
                    key,
                    py_repr_str(&x),
                    if wildcard { "" } else { " (no wildcards)" }
                ))
            }
        };
        let scheme_low = scheme.to_lowercase();
        let control = x.chars().any(|c| (c as u32) < 0x20 || c as u32 == 0x7f);
        if (scheme_low != "http" && scheme_low != "https") || rest.is_empty() || rest.contains('/') || rest.contains('*') || control {
            return Err(format!(
                "[server] error: {}: {} is not an origin like https://chat.example.com{}",
                key,
                py_repr_str(&x),
                if wildcard { "" } else { " (no wildcards)" }
            ));
        }
        out.push(x);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    // Mirrors the Python tests named in the module header.
    use super::*;
    use serde_json::json;

    /// A stand-in for Python's `email.message.Message`: header rows, parser defects, a folded body.
    struct TestHeaders {
        rows: Vec<(String, String)>,
        defects: bool,
        payload: bool,
    }

    impl TestHeaders {
        fn new(rows: &[(&str, &str)]) -> Self {
            Self { rows: rows.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(), defects: false, payload: false }
        }
    }

    impl HttpHeaders for TestHeaders {
        fn keys(&self) -> Vec<String> {
            self.rows.iter().map(|(k, _)| k.clone()).collect()
        }
        fn get_all(&self, name: &str) -> Vec<String> {
            self.rows.iter().filter(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.clone()).collect()
        }
        fn has_defects(&self) -> bool {
            self.defects
        }
        fn has_payload(&self) -> bool {
            self.payload
        }
    }

    const LOCAL: [&str; 3] = ["localhost", "127.0.0.1", "::1"];

    fn local_plus(extra: &[&str]) -> Vec<String> {
        let mut names: Vec<String> = LOCAL.iter().map(|n| n.to_string()).collect();
        names.extend(extra.iter().map(|n| n.to_string()));
        names
    }

    fn set(items: &[&str]) -> HashSet<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn the_host_name_of_a_header_or_origin() {
        // test_security.py::HostNames::test_host_name
        assert_eq!(host_name(Some("Example.COM:8080")), "example.com");
        assert_eq!(host_name(Some("localhost")), "localhost");
        assert_eq!(host_name(Some("[::1]:8095")), "::1");
        assert_eq!(host_name(Some("[::1]")), "::1");
        assert_eq!(host_name(Some("host.example.com.")), "host.example.com");
        assert_eq!(host_name(Some(&format!("localhost:{}", "9".repeat(5000)))), "localhost");
        for bad in ["", "a:b", "[]", "[]:80", "[::1", "[::1]x", "[::1]:", "localhost:", "localhost:\u{b2}", "[::1]:\u{b2}", "a b", "evil.com/x"] {
            assert_eq!(host_name(Some(bad)), "", "{}", bad);
        }
        assert_eq!(host_name(None), "");
    }

    #[test]
    fn the_allowed_host_names() {
        // test_security.py::HostNames::test_allowed_hosts_of
        assert_eq!(allowed_hosts_of(None).unwrap(), Vec::<String>::new());
        assert_eq!(allowed_hosts_of(Some(&json!("host.Example.com"))).unwrap(), ["host.example.com"]);
        assert_eq!(
            allowed_hosts_of(Some(&json!(["https://a.example.com:8443/x", ".example.org", "*", "box", "nas.lan"]))).unwrap(),
            ["a.example.com", ".example.org", "*", "box", "nas.lan"]
        );
        for bad in [json!(["bad name"]), json!(5), json!([3]), json!("http://")] {
            assert!(allowed_hosts_of(Some(&bad)).is_err(), "{}", bad);
        }
    }

    #[test]
    fn the_names_a_bind_address_answers_to() {
        // test_security.py::HostNames::test_names_from_the_bind_address (the mocked LAN address, here a seam).
        let lan = ["192.168.1.20".to_string()];
        let local: HashSet<String> = LOCAL.iter().map(|n| n.to_string()).collect();
        // This PC only: nothing else.
        assert_eq!(host_names_on("testbox", &lan, "127.0.0.1", &[], &[]), local);
        assert_eq!(host_names_on("testbox", &lan, "localhost", &[], &[]), local);
        // Other devices too.
        let names = host_names_on("testbox", &lan, "0.0.0.0", &[], &[]);
        assert!(names.contains("testbox"));
        assert!(names.contains("testbox.local"));
        assert!(names.contains("192.168.1.20"));
        assert!(host_names_on("testbox", &lan, "10.0.0.7", &[], &[]).contains("10.0.0.7"));
        let names = host_names_on("testbox", &lan, "127.0.0.1", &["host.example.com".to_string(), "*".to_string()], &["https://chat.example.net".to_string()]);
        assert!(names.contains("host.example.com"));
        assert!(names.contains("chat.example.net"));
        assert!(!names.contains("*"));
    }

    #[test]
    fn the_host_check_accepts_and_refuses() {
        // test_security.py::HostCheck
        let names = local_plus(&["box", ".example.org"]);
        for host in ["localhost:8095", "LOCALHOST", "127.0.0.1:1", "[::1]:8095", "192.168.1.20:8095", "[fe80::1]", "app.localhost:8095", "box:8095", "a.example.org", "example.org:443"] {
            assert!(host_allowed(Some(host), &names, false), "{}", host);
        }
        assert!(host_allowed(None, &names, false)); // no Host header
        assert!(host_allowed(Some(""), &names, false));
        // A rebinding page sends its own name; lookalikes of allowed names stay out.
        for host in ["evil.example.com", "evil.example.com:8095", "localhost.evil.com", "127.0.0.1.nip.io", "box.evil.com", "xexample.org", "bad host", "a:b:c:d:e:f:g:h:i"] {
            assert!(!host_allowed(Some(host), &names, false), "{}", host);
        }
        assert!(host_allowed(Some("evil.example.com"), &names, true)); // any_host
    }

    #[test]
    fn the_origin_check_accepts_and_refuses() {
        // test_security.py::OriginCheck
        let names = local_plus(&["box"]);
        // The server's own page, by port and by LAN IP.
        assert!(origin_allowed(Some("http://127.0.0.1:8095"), Some("127.0.0.1:8095"), &names, &[]));
        assert!(origin_allowed(Some("http://192.168.1.20:8095"), Some("192.168.1.20:8095"), &names, &[]));
        // A local app on another port.
        assert!(origin_allowed(Some("http://localhost:3000"), Some("127.0.0.1:8095"), &names, &[]));
        assert!(origin_allowed(Some("http://[::1]:3000/"), Some("127.0.0.1:8095"), &names, &[]));
        assert!(origin_allowed(Some("https://box"), Some("127.0.0.1:8095"), &names, &[]));
        // A listed origin, and cors_origins ["*"].
        assert!(origin_allowed(Some("https://chat.example.com"), Some("x"), &names, &["https://chat.example.com".to_string()]));
        assert!(origin_allowed(Some("https://any.example.com"), Some("x"), &names, &["*".to_string()]));
        // Browser extensions and desktop apps: no web site can send another scheme.
        for origin in ["chrome-extension://abcdef", "moz-extension://1234-5678", "app://."] {
            assert!(origin_allowed(Some(origin), Some("127.0.0.1:8095"), &names, &[]), "{}", origin);
        }
        for origin in ["http://evil.example.com", "http://1.2.3.4", "http://192.168.1.99:8095", "null", "", "http://localhost.evil.com", "https://box.evil.com", "://x"] {
            assert!(
                !origin_allowed(Some(origin), Some("127.0.0.1:8095"), &names, &["https://chat.example.com".to_string()]),
                "{}",
                origin
            );
        }
    }

    #[test]
    fn the_page_origin_check_splits_ports() {
        // test_security.py::PageOrigin::test_default_and_explicit_ports
        let names = local_plus(&[".example.org"]);
        for (origin, host, port) in [
            ("http://localhost", "localhost:8095", 80),
            ("http://localhost:80", "localhost:8095", 80),
            ("https://localhost", "localhost:8095", 443),
            ("https://localhost:443", "localhost:8095", 443),
            ("http://127.0.0.1", "127.0.0.1:8095", 80),
            ("http://[::1]", "[::1]:8095", 80),
            ("https://[::1]", "[::1]:8095", 443),
            ("http://[::1]:8080", "[::1]:8095", 8080),
            ("http://box.lan", "box.lan:8095", 80),
            ("https://app.example.org", "127.0.0.1:8095", 443),
            ("http://LOCALHOST", "localhost:8095", 80),
            ("http://localhost.:80", "localhost:8095", 80),
            ("http://localhost:443", "localhost:8095", 443),
            ("https://localhost:80", "localhost:8095", 80),
        ] {
            assert!(page_origin(Some(origin), Some(host), &names, port), "{} {} {}", origin, host, port);
        }
        for (origin, host, port) in [
            ("https://localhost", "localhost:8095", 80),
            ("http://localhost", "localhost:8095", 443),
            ("http://localhost", "localhost:8095", 8080),
            ("http://localhost:8080", "localhost:8095", 80),
            ("http://localhost:080", "localhost:8095", 80),
            ("http://localhost:08080", "localhost:8095", 8080),
            ("http://evil.example.com", "localhost:8095", 80),
            ("http://::1", "[::1]:8095", 80),
            ("http://fe80::8080", "fe80::8080", 8080),
            ("http://localhost:99999999", "localhost:8095", 80), // "9"*5000 would do; one digit shorter is the same branch
        ] {
            assert!(!page_origin(Some(origin), Some(host), &names, port), "{} {} {}", origin, host, port);
        }
        // The Python case verbatim: a 5000-digit port is simply never this server's.
        assert!(!page_origin(Some(&format!("http://localhost:{}", "9".repeat(5000))), Some("localhost:8095"), &names, 80));
    }

    #[test]
    fn the_peer_address_classes() {
        // test_image_sources.py::PeerClasses::test_table
        for address in ["127.0.0.1", "127.0.0.2", "127.255.255.254", "::1", "0:0:0:0:0:0:0:1", "::ffff:127.0.0.1", "::ffff:7f00:1", "::ffff:127.9.9.9"] {
            assert!(loopback_peer(address), "{}", address);
        }
        for address in ["10.0.0.1", "192.168.2.205", "172.17.0.1", "169.254.169.254", "::ffff:10.0.0.1", "0.0.0.0", "::", "::127.0.0.1", "fe80::1", "2001:db8::1", "", "localhost", "127.0.0.1.evil", "127.1"] {
            assert!(!loopback_peer(address), "{}", address);
        }
    }

    #[test]
    fn a_request_without_a_local_peer_is_remote() {
        // test_image_sources.py::PeerClasses::test_no_peer_is_remote
        let msg = TestHeaders::new(&[("Host", "127.0.0.1:1")]);
        for address in [None, Some(""), Some("  ")] {
            let why = remote_reason(address, Some(&msg));
            assert!(why == "no-peer" || why == "peer", "{:?}", address);
        }
        assert_eq!(remote_reason(Some("127.0.0.1"), None), "headers"); // no headers at all
        assert_eq!(remote_reason(Some("127.0.0.1"), Some(&msg)), "");
    }

    #[test]
    fn the_host_values_of_a_remote_check() {
        // test_image_sources.py::PeerClasses::test_host_values
        for host in ["127.0.0.1:8080", "localhost:8080", "LOCALHOST", "[::1]:8080", "127.0.0.2", "0.0.0.0:8080", "[::ffff:127.0.0.1]:1"] {
            let msg = TestHeaders::new(&[("Host", host)]);
            assert_eq!(remote_reason(Some("127.0.0.1"), Some(&msg)), "", "{}", host);
        }
        for host in ["box.tailnet.ts.net", "192.168.2.205:8080", "evil.example", "foo.localhost", "localhost.evil.example", "127.0.0.1.nip.io", "", "a b"] {
            let msg = TestHeaders::new(&[("Host", host)]);
            assert_eq!(remote_reason(Some("127.0.0.1"), Some(&msg)), "host", "{}", host);
        }
        // No Host header, and two of them: the parser drops or the check refuses either way.
        let none = TestHeaders::new(&[]);
        assert_eq!(remote_reason(Some("127.0.0.1"), Some(&none)), "host");
        let doubled = TestHeaders::new(&[("Host", "127.0.0.1"), ("Host", "127.0.0.1")]);
        assert_eq!(remote_reason(Some("127.0.0.1"), Some(&doubled)), "host");
    }

    #[test]
    fn the_proxy_and_origin_reasons() {
        // remote_reason's other branches (Python: test_image_sources.py + handler-level tests).
        let forwarded = TestHeaders { rows: vec![("X-Forwarded-For".into(), "1.2.3.4".into()), ("Host".into(), "127.0.0.1:1".into())], defects: false, payload: false };
        assert_eq!(remote_reason(Some("127.0.0.1"), Some(&forwarded)), "forwarded");
        let mut defective = TestHeaders::new(&[("Host", "127.0.0.1:1")]);
        defective.defects = true;
        assert_eq!(remote_reason(Some("127.0.0.1"), Some(&defective)), "headers");
        let mut with_body = TestHeaders::new(&[("Host", "127.0.0.1:1")]);
        with_body.payload = true;
        assert_eq!(remote_reason(Some("127.0.0.1"), Some(&with_body)), "headers");
        let with_origin = TestHeaders::new(&[("Host", "127.0.0.1:1"), ("Origin", "http://evil.example")]);
        assert_eq!(remote_reason(Some("127.0.0.1"), Some(&with_origin)), "origin");
        let with_fetch = TestHeaders::new(&[("Host", "127.0.0.1:1"), ("Sec-Fetch-Site", "same-site")]);
        assert_eq!(remote_reason(Some("127.0.0.1"), Some(&with_fetch)), "origin");
        let with_fetch_none = TestHeaders::new(&[("Host", "127.0.0.1:1"), ("Sec-Fetch-Site", "none")]);
        assert_eq!(remote_reason(Some("127.0.0.1"), Some(&with_fetch_none)), ""); // a desktop app's main process
        // A private network peer, under its own name.
        let lan = TestHeaders::new(&[("Host", "box.lan")]);
        assert!(on_private_network(Some("192.168.2.205"), Some(&lan), &["box.lan".to_string()]));
        assert!(!on_private_network(Some("192.168.2.205"), Some(&lan), &["other.lan".to_string()]));
        assert!(!on_private_network(Some("203.0.113.9"), Some(&lan), &["box.lan".to_string()])); // not private
        // private_peer's networks, IPv4-mapped too.
        for address in ["10.1.2.3", "172.16.0.1", "172.31.255.254", "192.168.1.1", "169.254.1.1", "fd00::1", "fc00::1", "fe80::1", "::ffff:10.0.0.1"] {
            assert!(private_peer(address), "{}", address);
        }
        for address in ["172.15.0.1", "172.32.0.1", "11.0.0.1", "100.64.0.1", "ff00::1", "2001:db8::1", "8.8.8.8", ""] {
            assert!(!private_peer(address), "{}", address);
        }
    }

    #[test]
    fn the_own_page_check() {
        // test_security.py::OverHttp::test_own_page_case_insensitive_and_scheme_checked (the pure half).
        let own = TestHeaders::new(&[("Origin", "http://127.0.0.1:8095"), ("Host", "127.0.0.1:8095"), ("Sec-Fetch-Site", "same-origin")]);
        assert!(own_page(Some(&own)));
        let upper = TestHeaders::new(&[("Origin", "HTTP://127.0.0.1:8095"), ("Host", "127.0.0.1:8095"), ("Sec-Fetch-Site", "SAME-ORIGIN")]);
        assert!(own_page(Some(&upper)));
        let cross = TestHeaders::new(&[("Origin", "http://evil.example"), ("Host", "127.0.0.1:8095"), ("Sec-Fetch-Site", "same-origin")]);
        assert!(!own_page(Some(&cross)));
        let no_origin = TestHeaders::new(&[("Host", "127.0.0.1:8095")]);
        assert!(!own_page(Some(&no_origin))); // a request without an Origin is not a page's
        let two_origins = TestHeaders::new(&[("Origin", "http://127.0.0.1:8095"), ("Origin", "http://evil.example"), ("Host", "127.0.0.1:8095")]);
        assert!(!own_page(Some(&two_origins)));
        let cross_site = TestHeaders::new(&[("Origin", "http://127.0.0.1:8095"), ("Host", "127.0.0.1:8095"), ("Sec-Fetch-Site", "same-site")]);
        assert!(!own_page(Some(&cross_site)));
        // The page-origin family.
        assert!(on_this_machine(Some("127.0.0.1"), Some(&own)));
        assert!(!on_this_machine(Some("203.0.113.9"), Some(&own))); // another machine's peer
        let lan_host = TestHeaders::new(&[("Host", "box.lan")]);
        assert!(may_edit(Some("192.168.2.205"), Some(&lan_host), "", &["box.lan".to_string()])); // a private network
        assert!(!may_edit(Some("203.0.113.9"), Some(&no_origin), "", &[])); // neither key, nor local, nor private
        assert!(may_edit(Some("203.0.113.9"), Some(&no_origin), "s3cret", &[])); // the key decides
        assert!(may_save(Some("127.0.0.1"), Some(&own), "", &[]));
        assert!(!may_save(Some("203.0.113.9"), Some(&own), "", &[])); // not from this machine
        assert!(may_save(Some("203.0.113.9"), Some(&own), "s3cret", &[])); // the key, from any page of its own
    }

    #[test]
    fn the_key_loses_what_a_header_cannot_carry() {
        // test_security.py::ApiKeyForms
        assert_eq!(api_key_of(Some(&json!(" s3cret "))).unwrap(), "s3cret");
        assert_eq!(api_key_of(Some(&json!("s3cret\r\n"))).unwrap(), "s3cret");
        assert_eq!(api_key_of(Some(&json!("two words"))).unwrap(), "two words");
        assert_eq!(api_key_of(Some(&json!(12345))).unwrap(), "12345");
        assert_eq!(api_key_of(Some(&json!(""))).unwrap(), "");
        assert_eq!(api_key_of(None).unwrap(), "");
        for blank in [" ", "\r\n", "\t "] {
            assert!(api_key_of(Some(&json!(blank))).is_err(), "{}", blank);
        }
    }

    #[test]
    fn a_key_file_gives_its_first_line() {
        // test_security.py::ApiKeyForms::test_a_key_file_gives_its_first_line + the BOM case.
        let dir = std::env::temp_dir();
        let path = dir.join(format!("basalt_security_key_{}.txt", uuid::Uuid::new_v4()));
        let p = path.to_str().unwrap().to_string();
        std::fs::write(&path, "s3cret\nnotes\n").unwrap();
        assert_eq!(api_key_of(Some(&json!(api_key_from_file(&p).unwrap()))).unwrap(), "s3cret");
        std::fs::write(&path, "\ns3cret\n").unwrap();
        let err = api_key_from_file(&p).unwrap_err();
        assert!(err.contains("no key in its first line"), "{}", err);
        let err = api_key_from_file(&format!("{}.missing", p)).unwrap_err();
        assert!(err.starts_with("--api-key-file"), "{}", err);

        // The BOM is not part of the key, and a key outside ASCII arrives as UTF-8 or as Latin-1.
        std::fs::write(&path, b"\xef\xbb\xbfs3cret\r\nnotes\r\n").unwrap();
        let key = api_key_of(Some(&json!(api_key_from_file(&p).unwrap()))).unwrap();
        assert_eq!(key, "s3cret");
        assert!(key_matches(b"s3cret", &key));
        std::fs::write(&path, [&b"\xef\xbb\xbf"[..], "clé".as_bytes()].concat()).unwrap();
        let key = api_key_of(Some(&json!(api_key_from_file(&p).unwrap()))).unwrap();
        assert_eq!(key, "clé");
        // What the HTTP layer hands the check: the key's UTF-8 bytes, raw.
        assert!(key_matches("clé".as_bytes(), &key));
        for blank in [b"\xef\xbb\xbf\r\ns3cret\n".to_vec(), b"\xef\xbb\xbf \t \r\ns3cret\n".to_vec(), b"\xef\xbb\xbf".to_vec()] {
            std::fs::write(&path, &blank).unwrap();
            let err = api_key_from_file(&p).unwrap_err();
            assert!(err.contains("no key in its first line"), "{}", err);
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn a_key_outside_ascii_matches_as_utf8_and_as_latin1() {
        // test_security.py::ApiKeyForms::test_a_key_outside_ascii_matches_as_utf8_and_as_latin1
        fn as_read(key: &str, enc: &str) -> Vec<u8> {
            match enc {
                "utf-8" => key.as_bytes().to_vec(), // UTF-8 bytes, each one a Latin-1 character
                _ => key.chars().map(|c| c as u8).collect(), // Latin-1 bytes
            }
        }
        assert!(key_matches(b"s3cret", "s3cret"));
        assert!(!key_matches(b"s3cret ", "s3cret"));
        assert!(!key_matches(b"", "s3cret"));
        assert!(key_matches(&as_read("clé", "utf-8"), "clé"));
        assert!(key_matches(&as_read("clé", "latin-1"), "clé"));
        assert!(key_matches(&as_read("ключ", "utf-8"), "ключ"));
        assert!(!key_matches(&as_read("ключ", "utf-8"), "ключx"));
    }

    #[test]
    fn the_exposure_test_and_the_url_forms() {
        // test_config.py::test_exposed_without_key
        assert!(exposed_without_key("0.0.0.0", ""));
        assert!(!exposed_without_key("0.0.0.0", "k"));
        assert!(!exposed_without_key("127.0.0.1", ""));
        // url_host maps wildcards to loopback and brackets IPv6 literals.
        assert_eq!(url_host("0.0.0.0"), "127.0.0.1");
        assert_eq!(url_host(""), "127.0.0.1");
        assert_eq!(url_host("::"), "127.0.0.1");
        assert_eq!(url_host("::1"), "[::1]");
        assert_eq!(url_host("[::1]"), "[::1]");
        assert_eq!(url_host("192.168.1.20"), "192.168.1.20");
        // The frame policy names this server's own origins and the trusted ones.
        assert_eq!(
            frame_ancestors(&[]),
            "frame-ancestors 'self' http://localhost:* http://127.0.0.1:* https://localhost:* https://127.0.0.1:*"
        );
        assert_eq!(
            frame_ancestors(&["https://chat.example.net/".to_string()]),
            "frame-ancestors 'self' http://localhost:* http://127.0.0.1:* https://localhost:* https://127.0.0.1:* https://chat.example.net"
        );
    }

    #[test]
    fn the_configured_origins_are_checked_and_cleaned() {
        // origins_of (Python: the --cors-origin config path; SystemExit -> Err here).
        assert_eq!(origins_of(None, "cors_origins", false).unwrap(), Vec::<String>::new());
        assert_eq!(origins_of(Some(&json!("")), "cors_origins", false).unwrap(), Vec::<String>::new());
        assert_eq!(origins_of(Some(&json!([])), "cors_origins", false).unwrap(), Vec::<String>::new());
        assert_eq!(
            origins_of(Some(&json!("https://chat.example.com/")), "cors_origins", false).unwrap(),
            ["https://chat.example.com"]
        );
        assert!(origins_of(Some(&json!("https://a.com")), "cors_origins", false).is_ok());
        assert!(origins_of(Some(&json!("http://a.com")), "cors_origins", false).is_ok());
        // "*" only with the wildcard.
        assert_eq!(origins_of(Some(&json!("*")), "cors_origins", true).unwrap(), ["*"]);
        let err = origins_of(Some(&json!("*")), "cors_origins", false).unwrap_err();
        assert!(err.contains("(no wildcards)"), "{}", err);
        // A path, a wildcard inside, a control character, a non-http(s) scheme: all refused.
        for bad in ["https://a.com/path", "https://*.example.com", "https://a.com/\u{7f}", "ftp://a.com", "://x", "chat.example.com"] {
            assert!(origins_of(Some(&json!(bad)), "cors_origins", true).is_err(), "{}", bad);
        }
        // A bad entry in a list, and a non-string entry.
        assert!(origins_of(Some(&json!(["https://a.com", "bad"])), "cors_origins", true).is_err());
        assert!(origins_of(Some(&json!([5])), "cors_origins", true).is_err());
        assert!(origins_of(Some(&json!(5)), "cors_origins", true).is_err());
    }

    #[test]
    fn the_is_ip_test() {
        assert!(is_ip("127.0.0.1"));
        assert!(is_ip("::1"));
        assert!(is_ip("fe80::1"));
        assert!(!is_ip("localhost"));
        assert!(!is_ip("127.1"));
        assert!(!is_ip(""));
    }
}