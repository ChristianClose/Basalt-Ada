#[allow(unused_imports)]
use super::*;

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
pub(super) fn ipv4_mapped_or_self(ip: IpAddr) -> IpAddr {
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
pub(super) fn loopback_host(host: Option<&str>) -> bool {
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
