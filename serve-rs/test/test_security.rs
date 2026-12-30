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
