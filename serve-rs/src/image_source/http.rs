#[allow(unused_imports)]
use super::*;

// ------------------------------------------------------------------------------------------------ URLs
/// The response body, capped: a `write` past the cap is the `OverflowError` `_read_response` raises, signalled by
/// `overflow` so `copy_to` stops at the cap instead of buffering a hostile body in full.
pub(super) struct BodyCap {
    pub(super) buf: Vec<u8>,
    pub(super) limit: usize,
    pub(super) overflow: bool,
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
pub(super) fn timeout_refused(allowed: &ImageSources, kind: &Kind, source: &str) -> ImageError {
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
pub(super) fn bounded(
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
pub(super) fn split_url(source: &str) -> Result<(String, String, Option<u16>, bool), ImageError> {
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
pub(super) fn read_capped(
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

#[derive(Default)]
pub(super) struct PinnedResolver(pub(super) std::sync::Mutex<std::collections::HashMap<String, (Vec<SocketAddr>, usize)>>);

impl PinnedResolver {
    pub(super) fn pin(&self, host: &str, addrs: Vec<SocketAddr>) -> PinGuard<'_> {
        let mut map = self.0.lock().unwrap_or_else(|e| e.into_inner());
        match map.get_mut(host) {
            Some((existing, refs)) => {
                *existing = addrs;
                *refs += 1;
            }
            None => {
                map.insert(host.to_string(), (addrs, 1));
            }
        }
        PinGuard {
            resolver: self,
            host: host.to_string(),
        }
    }
}

pub(super) struct PinGuard<'a> {
    resolver: &'a PinnedResolver,
    host: String,
}

impl Drop for PinGuard<'_> {
    fn drop(&mut self) {
        let mut map = self.resolver.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, refs)) = map.get_mut(&self.host) {
            *refs = refs.saturating_sub(1);
            if *refs == 0 {
                map.remove(&self.host);
            }
        }
    }
}

impl reqwest::dns::Resolve for PinnedResolver {
    fn resolve(&self, name: reqwest::dns::Name) -> reqwest::dns::Resolving {
        let host = name.as_str().to_ascii_lowercase();
        let addrs = self
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&host)
            .map(|(list, _)| list.clone());
        Box::pin(async move {
            match addrs {
                Some(list) => Ok(Box::new(list.into_iter()) as reqwest::dns::Addrs),
                None => Err(Box::new(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    format!("unpinned host {host}"),
                )) as Box<dyn std::error::Error + Send + Sync>),
            }
        })
    }
}

static LOCAL_HTTP_CLIENT: LazyLock<Result<reqwest::blocking::Client, String>> = LazyLock::new(|| {
    reqwest::blocking::Client::builder()
        .redirect(reqwest::redirect::Policy::default())
        .no_proxy()
        .timeout(Duration::from_secs_f64(IMAGE_READ_S))
        .user_agent(USER_AGENT)
        .build()
        .map_err(|e| e.to_string())
});

static PINNED_DNS: LazyLock<std::sync::Arc<PinnedResolver>> =
    LazyLock::new(|| std::sync::Arc::new(PinnedResolver::default()));

static REMOTE_HTTP_CLIENT: LazyLock<Result<reqwest::blocking::Client, String>> = LazyLock::new(|| {
    reqwest::blocking::Client::builder()
        .dns_resolver(PINNED_DNS.clone())
        .redirect(reqwest::redirect::Policy::none())
        .no_proxy()
        .pool_idle_timeout(Duration::from_secs(30))
        .timeout(Duration::from_secs_f64(IMAGE_READ_S))
        .user_agent(USER_AGENT)
        .build()
        .map_err(|e| e.to_string())
});

/// A URL a local client names: no pinning and no policy on the answer, but the same cap and the same deadline, and
/// a redirect is followed (`_read_local_url`).
pub(super) fn read_local_url(source: &str, allowed: &ImageSources, kind: &Kind) -> Result<Vec<u8>, ImageError> {
    let client = LOCAL_HTTP_CLIENT.as_ref().map_err(|e| {
        local_failed(
            allowed,
            &format!("the {} URL could not be read", kind.noun),
            source,
            e,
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
pub(super) fn read_allowed_url(source: &str, allowed: &ImageSources, kind: &Kind) -> Result<Vec<u8>, ImageError> {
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
    let client = REMOTE_HTTP_CLIENT
        .as_ref()
        .map_err(|e| fetch_failed(e))?;
    let _pin_guard = if !is_ip(&host) {
        Some(PINNED_DNS.pin(&host, addresses))
    } else {
        None
    };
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
