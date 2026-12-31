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

#[test]
fn pinned_resolver_refcounts_concurrent_pins_and_cleans_up_on_drop() {
    let resolver = PinnedResolver::default();
    let addr: SocketAddr = "93.184.216.34:443".parse().unwrap();

    let g1 = resolver.pin("example.com", vec![addr]);
    let g2 = resolver.pin("example.com", vec![addr]);
    let g_other = resolver.pin("cdn.example.com", vec![addr]);
    assert_eq!(resolver.0.lock().unwrap().get("example.com").map(|(_, r)| *r), Some(2));
    assert_eq!(resolver.0.lock().unwrap().len(), 2);

    drop(g1);
    assert_eq!(
        resolver.0.lock().unwrap().get("example.com").map(|(_, r)| *r),
        Some(1),
        "dropping one concurrent pin must keep the entry active for the other"
    );

    drop(g2);
    assert!(!resolver.0.lock().unwrap().contains_key("example.com"));
    assert_eq!(resolver.0.lock().unwrap().len(), 1);

    drop(g_other);
    assert!(resolver.0.lock().unwrap().is_empty());
}
