use super::*;

/// The page-origin script points at the API by the host the browser opened the page by
/// (test_serve_split.py::test_the_page_finds_the_api_by_the_host_it_was_opened_by).
#[test]
fn the_page_origin_script_points_at_the_api() {
    // No API address of its own: the browser's own hostname, the API's port.
    let script = String::from_utf8(api_origin_script(None, 8080)).unwrap();
    assert!(script.contains("location.hostname"), "{script}");
    assert!(script.contains(":8080/"), "{script}");
    assert!(!script.contains("127.0.0.1"), "{script}");
    // An API on an address of its own: the address is the JSON-encoded host.
    let own = String::from_utf8(api_origin_script(Some("10.0.0.5"), 8080)).unwrap();
    assert!(own.contains("\"10.0.0.5\""), "{own}");
    // A host holding a closing script tag cannot break out of the element: the `<` is escaped,
    // so nothing before the real closing tag holds a "</script".
    let hostile = String::from_utf8(api_origin_script(Some("</script>"), 1)).unwrap();
    let head = hostile.split("</script>").next().unwrap();
    assert!(!head.contains("</script"), "{head}");
}

/// The surface split answers each listener its own (test_serve_split.py).
#[test]
fn the_surface_split_answers_each_listener_its_own() {
    // One socket (surface None) answers everything.
    assert!(serves("/v1/chat/completions", None));
    assert!(serves("/api-monitor", None));
    assert!(serves("/status", None));
    // The health checks and the docs answer on both listeners.
    for path in BOTH_PATHS {
        assert!(serves(path, Some(Surface::Api)), "{path}");
        assert!(serves(path, Some(Surface::Web)), "{path}");
    }
    // A page route answers on the web listener and 404s on the API one.
    assert!(serves("/api/totals-reset", Some(Surface::Web)));
    assert!(!serves("/api/totals-reset", Some(Surface::Api)));
    assert!(serves("/web/app.js", Some(Surface::Web)));
    assert!(!serves("/web/app.js", Some(Surface::Api)));
    assert!(serves("/fonts/x.woff2", Some(Surface::Web)));
    // A client API answers on the API listener and 404s on the web one.
    assert!(serves("/v1/chat/completions", Some(Surface::Api)));
    assert!(!serves("/v1/chat/completions", Some(Surface::Web)));
    assert!(serves("/tokenize", Some(Surface::Api)));
    assert!(!serves("/tokenize", Some(Surface::Web)));
    // The status endpoints: /status is the page's own (it shows the last answer's tail), so it
    // answers on the web listener; /metrics, /v1/status and /slots are client APIs. Python's
    // test_serve_split.py asserts /status 404s on the API listener and /metrics 404s on the
    // web one; the split below is that classification, on every status route.
    assert!(serves("/status", Some(Surface::Web)));
    assert!(!serves("/status", Some(Surface::Api)));
    assert!(serves("/metrics", Some(Surface::Api)));
    assert!(!serves("/metrics", Some(Surface::Web)));
    assert!(serves("/v1/status", Some(Surface::Api)));
    assert!(!serves("/v1/status", Some(Surface::Web)));
    assert!(serves("/slots", Some(Surface::Api)));
    assert!(!serves("/slots", Some(Surface::Web)));
    // /props is a client API like the rest of the status surface, not the page's own.
    assert!(serves("/props", Some(Surface::Api)));
    assert!(!serves("/props", Some(Surface::Web)));
}

/// The request target is normalised: no query, no trailing slash, the doubled /v1 undone.
#[test]
fn the_request_target_is_normalised() {
    assert_eq!(request_path("/v1/chat/completions?beta=true"), "/v1/chat/completions");
    assert_eq!(request_path("/foo/"), "/foo");
    assert_eq!(request_path("/"), "");
    assert_eq!(request_path("/v1/v1/messages"), "/v1/messages");
    assert_eq!(request_path("/v1/v1/messages/count_tokens"), "/v1/messages/count_tokens");
    // A query on an aliased path is stripped before the alias is undone.
    assert_eq!(request_path("/v1/v1/messages?stream=true"), "/v1/messages");
    // An ordinary path is untouched.
    assert_eq!(request_path("/v1/models"), "/v1/models");
}

/// An unserved OpenAI family is refused whole, segment-wise; a partly served one is not.
#[test]
fn an_unserved_openai_family_is_refused_whole() {
    assert_eq!(unimplemented_family("/v1/files"), Some("/v1/files"));
    assert_eq!(unimplemented_family("/v1/files/file-1/content"), Some("/v1/files"));
    assert_eq!(unimplemented_family("/v1/filestore"), None);
    // A family it partly serves is not listed.
    assert_eq!(unimplemented_family("/v1/chat/completions"), None);
    assert_eq!(unimplemented_family("/v1/messages"), None);
    assert_eq!(unimplemented_family("/v1/models"), None);
    assert_eq!(unimplemented_family("/health"), None);
}

/// The route tables name the routes they guard.
#[test]
fn the_route_tables_name_the_routes_they_guard() {
    // The alias targets are themselves POST-only routes.
    for &(_, real) in V1_V1_ALIASES {
        assert!(POST_ONLY_PATHS.contains(&real), "{real}");
    }
    // A state-changing route carries the description its same-origin check quotes.
    assert_eq!(own_page_route("/sleep"), Some("the model can be put to sleep or woken"));
    assert_eq!(own_page_route("/v1/trim"), Some("the engine's memory can be trimmed"));
    assert_eq!(own_page_route("/api/monitor/clear"), Some("the request monitor can be cleared"));
    assert_eq!(own_page_route("/nope"), None);
    // A client API is not a state-changing page route.
    assert_eq!(own_page_route("/v1/chat/completions"), None);
}

/// A GET no route claimed is told the method, the family, or "not found" — and a POST's tail
/// differs (handler.py do_GET's tail and do_POST's tail, lines 579-587 and 837-845).
#[test]
fn an_unrouted_request_is_told_the_method_family_or_not_found() {
    // A non-POST on a POST-only route: 405 naming the method, with Allow: POST.
    let refusal = unrouted("GET", "/v1/completions");
    assert_eq!(refusal.status, 405);
    assert_eq!(refusal.headers, vec![("Allow", "POST")]);
    assert_eq!(refusal.body["error"]["type"], "invalid_request_error");
    assert_eq!(
        refusal.body["error"]["message"],
        "/v1/completions answers a POST, not a GET"
    );
    // A GET on a POST-only route that is also an alias target reads as the real path's refusal.
    assert_eq!(unrouted("GET", "/tokenize").status, 405);

    // An unserved OpenAI family: 501 naming what the server serves, for either method.
    for method in ["GET", "POST"] {
        let refusal = unrouted(method, "/v1/files");
        assert_eq!(refusal.status, 501, "{method}");
        assert_eq!(refusal.body["error"]["type"], "unsupported", "{method}");
        assert_eq!(refusal.body["error"]["code"], "unsupported_endpoint", "{method}");
        assert!(
            refusal.body["error"]["message"]
                == "/v1/files is not implemented: this server serves /v1/chat/completions, /v1/completions, /v1/responses and /v1/messages",
            "{method}: {}",
            refusal.body["error"]["message"]
        );
    }
    // A family's subpaths are refused for the family, not as unknown URLs.
    let sub = unrouted("GET", "/v1/files/file-1/content");
    assert_eq!(sub.status, 501);
    assert!(sub.body["error"]["message"].as_str().unwrap().starts_with("/v1/files "));

    // A GET to anything else unrouted: a plain 404, including a family lookalike.
    let refusal = unrouted("GET", "/nope");
    assert_eq!(refusal.status, 404);
    assert_eq!(refusal.body, json!({"error": {"message": "not found"}}));
    assert_eq!(unrouted("GET", "/v1/filestore").status, 404);

    // A POST no route claimed: an unknown /v1/ path in OpenAI's own shape, which clients parse.
    let refusal = unrouted("POST", "/v1/nope");
    assert_eq!(refusal.status, 404);
    assert_eq!(refusal.body["error"]["type"], "invalid_request_error");
    assert_eq!(refusal.body["error"]["code"], "unknown_url");
    assert_eq!(refusal.body["error"]["message"], "Invalid URL (POST /v1/nope)");
    assert_eq!(refusal.body["error"]["param"], Value::Null);
    // A POST to a non-/v1/ unknown path: a plain 404, not the OpenAI shape.
    let refusal = unrouted("POST", "/nope");
    assert_eq!(refusal.status, 404);
    assert_eq!(refusal.body, json!({"error": {"message": "not found"}}));
}

/// OPTIONS is answered, but with no cors_origins no origin of another page is let in: no
/// Access-Control-Allow-Origin goes out (test_live_usage.py::test_cors_is_off_by_default).
#[test]
fn cors_is_off_by_default() {
    let headers = cors_headers(
        "/v1/chat/completions",
        Some("https://chat.example.com"),
        &[],
        false,
        Some("authorization, content-type"),
    );
    assert!(headers.is_none(), "no cors_origins must let no origin in");
    // An origin the wildcard would cover still gets nothing without a configured origin.
    assert!(cors_headers("/v1/chat/completions", Some("https://any.example.com"), &[], false, None).is_none());
}

/// The configured origins are let in on the API, and only they (and the wildcard) — and never
/// on the server's own controls (test_live_usage.py::test_cors_for_the_configured_origins_on_the_api_only).
#[test]
fn cors_for_the_configured_origins() {
    let origins = vec!["https://chat.example.com".to_string()];
    fn header<'a>(headers: &'a [(&'static str, String)], name: &str) -> Option<&'a str> {
        headers.iter().find(|(k, _)| *k == name).map(|(_, v)| v.as_str())
    }
    // The listed origin on a /v1/ path: the origin is allowed and echoed, and Vary: Origin goes
    // out so a cache does not serve one origin's headers to another.
    let headers =
        cors_headers("/v1/chat/completions", Some("https://chat.example.com"), &origins, false, Some("authorization, content-type"))
            .unwrap();
    assert_eq!(header(&headers, "Access-Control-Allow-Origin"), Some("https://chat.example.com"));
    assert!(header(&headers, "Access-Control-Allow-Methods").unwrap().contains("OPTIONS"));
    // The requested headers are echoed back ("*" does not cover Authorization).
    assert!(header(&headers, "Access-Control-Allow-Headers").unwrap().contains("authorization"));
    assert_eq!(header(&headers, "Vary"), Some("Origin"));
    assert_eq!(header(&headers, "Access-Control-Max-Age"), Some("600"));
    assert_eq!(header(&headers, "Access-Control-Expose-Headers"), Some("X-Request-Id"));

    // An origin that is not listed gets nothing.
    assert!(cors_headers("/v1/chat/completions", Some("https://evil.example.com"), &origins, false, None).is_none());
    // A non-/v1/ path (the server's own controls) never gets CORS, listed origin or not.
    assert!(cors_headers("/unload", Some("https://chat.example.com"), &origins, false, None).is_none());
    // A trailing slash on the Origin is trimmed before the match, as handler.py rstrips it.
    assert!(cors_headers("/v1/chat/completions", Some("https://chat.example.com/"), &origins, false, None).is_some());

    // The server's own page on split ports is let in even when it is not listed.
    let split = cors_headers("/v1/chat/completions", Some("http://127.0.0.1:8080"), &origins, true, None);
    assert_eq!(header(&split.unwrap(), "Access-Control-Allow-Origin"), Some("http://127.0.0.1:8080"));

    // The wildcard lets every origin in, and adds no Vary (the answer does not depend on the origin).
    let any = vec!["*".to_string()];
    let headers = cors_headers("/v1/messages", Some("https://any.example.com"), &any, false, None).unwrap();
    assert_eq!(header(&headers, "Access-Control-Allow-Origin"), Some("*"));
    assert!(header(&headers, "Vary").is_none());
}

/// The requested headers are echoed back, or replaced by the default list when they are empty,
/// oversized, or hold a character the echo would not survive (handler.py's `_cors`).
#[test]
fn the_requested_headers_are_echoed_or_replaced() {
    let any = vec!["*".to_string()];
    let allow_headers = |requested: Option<&str>| {
        let headers = cors_headers("/v1/x", Some("https://a.example.com"), &any, false, requested).unwrap();
        headers
            .iter()
            .find(|(k, _)| *k == "Access-Control-Allow-Headers")
            .unwrap()
            .1
            .clone()
    };
    // A valid requested list is echoed back verbatim.
    assert_eq!(allow_headers(Some("authorization, content-type")), "authorization, content-type");
    // Empty, blank, oversized, or a character outside the token charset falls back to the default.
    assert_eq!(allow_headers(None), DEFAULT_ALLOW_HEADERS);
    assert_eq!(allow_headers(Some("   ")), DEFAULT_ALLOW_HEADERS);
    assert_eq!(allow_headers(Some(&"a".repeat(4097))), DEFAULT_ALLOW_HEADERS);
    assert_eq!(allow_headers(Some("authorization; content-type")), DEFAULT_ALLOW_HEADERS);
    // The boundary: exactly 4096 characters is echoed.
    assert_eq!(allow_headers(Some(&"a".repeat(4096))), "a".repeat(4096));
}

/// valid_cors_headers mirrors `_CORS_HEADER_RE.fullmatch`: the HTTP token charset plus comma and
/// space, the whole string.
#[test]
fn the_cors_header_charset_is_the_token_charset_plus_comma_and_space() {
    assert!(valid_cors_headers("authorization"));
    assert!(valid_cors_headers("authorization, content-type"));
    assert!(valid_cors_headers("x-api-key"));
    assert!(valid_cors_headers("anthropic-version"));
    assert!(valid_cors_headers(
        "!#$%&'*+-.^_`|~0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz, "
    ));
    // The whole string must match: a character outside the charset fails, as does an empty one.
    assert!(!valid_cors_headers(""));
    assert!(!valid_cors_headers("authorization; content-type")); // ';' is not a token char
    assert!(!valid_cors_headers("authorization: content-type")); // ':' is not a token char
    assert!(!valid_cors_headers("authorization\tcontent-type")); // a tab is not a token char
    assert!(!valid_cors_headers("café")); // non-ASCII is not in 0-9A-Za-z
    assert!(!valid_cors_headers("a/b")); // '/' is not a token char
}

/// The API key check: with no key every request passes; with one, the Bearer token (matched
/// case-insensitively on the scheme, trimmed) or the x-api-key header decides. Mirrors
/// handler.py's `_authorized` and the key assertions in test_live_usage.py.
#[test]
fn the_api_key_check_passes_or_refuses() {
    // No key set: every request is authorised.
    assert!(unauthorized("", Some("Bearer whatever"), None).is_none());
    assert!(unauthorized("", None, None).is_none());
    // The right key, as a Bearer token (any scheme case) or the x-api-key header.
    assert!(unauthorized("s3cret", Some("Bearer s3cret"), None).is_none());
    assert!(unauthorized("s3cret", Some("bearer s3cret"), None).is_none());
    assert!(unauthorized("s3cret", None, Some("s3cret")).is_none());
    // A Bearer token with surrounding space is trimmed before the match.
    assert!(unauthorized("s3cret", Some("Bearer   s3cret  "), None).is_none());
    // The wrong key, or none given, is a 401 in the OpenAI authentication_error shape.
    let refusal = unauthorized("s3cret", Some("Bearer wrong"), Some("also-wrong")).unwrap();
    assert_eq!(refusal.status, 401);
    assert_eq!(refusal.body["error"]["type"], "authentication_error");
    assert_eq!(refusal.body["error"]["message"], "missing or wrong API key");
    assert!(refusal.headers.is_empty());
    assert!(unauthorized("s3cret", None, None).is_some());
}

/// The asset routes' content types and cache control, and their 404s (handler.py's `/fonts/` and
/// `/web/` do_GET branches): a font must be a .woff2, a web asset must carry one of the five
/// known extensions, and a name carrying a path separator or a file that is not there is a 404.
#[test]
fn an_asset_is_served_by_its_type_or_refused() {
    // Fonts: a .woff2 is served as a font; anything else is a 404.
    assert_eq!(asset("fonts", "geist.woff2", true), Some(("font/woff2", "max-age=86400")));
    assert_eq!(asset("fonts", "OFL.txt", true), None);
    assert_eq!(asset("fonts", "geist.woff2", false), None); // not on disk
    assert_eq!(asset("fonts", "sub/geist.woff2", true), None); // a separator
    assert_eq!(asset("fonts", "sub\\geist.woff2", true), None); // a backslash

    // Web assets: the five known extensions, each with its content type and no-cache.
    assert_eq!(
        asset("web", "app.css", true),
        Some(("text/css; charset=utf-8", "no-cache"))
    );
    assert_eq!(
        asset("web", "app.js", true),
        Some(("text/javascript; charset=utf-8", "no-cache"))
    );
    assert_eq!(asset("web", "favicon.svg", true), Some(("image/svg+xml", "no-cache")));
    assert_eq!(asset("web", "salty.png", true), Some(("image/png", "no-cache")));
    assert_eq!(
        asset("web", "salty-card-rune.webp", true),
        Some(("image/webp", "no-cache"))
    );
    // An unknown extension, a missing file, or a separator is a 404.
    assert_eq!(asset("web", "notes.txt", true), None);
    assert_eq!(asset("web", "app.css", false), None);
    assert_eq!(asset("web", "sub/app.css", true), None);
    // An unknown kind is a 404.
    assert_eq!(asset("media", "app.css", true), None);
}

/// `os.path.splitext`'s extension: the text from the last dot, but only when a non-dot character
/// precedes it — a name that is all dots, or whose dots only lead it, has no extension. These are
/// Python's own answers (checked against os.path.splitext).
#[test]
fn the_extension_is_the_last_dot_past_a_non_dot_character() {
    assert_eq!(splitext("app.css"), ".css");
    assert_eq!(splitext("a.b.c"), ".c");
    assert_eq!(splitext(".hidden.css"), ".css");
    assert_eq!(splitext("a..b"), ".b");
    assert_eq!(splitext("foo."), "."); // a trailing dot is an extension
    assert_eq!(splitext(".css"), ""); // a leading dot alone is not
    assert_eq!(splitext("..."), "");
    assert_eq!(splitext("..css"), "");
    assert_eq!(splitext("webp"), ""); // no dot at all
    assert_eq!(splitext(""), "");
}

/// The query parameters handler.py's `_salty` reads out of `parse_qs`: the first non-blank value
/// of a name, percent-decoded the way `unquote` does (test_salty_api.py::Routes sends its queries
/// percent-encoded, and `one` takes `[0]`).
#[test]
fn the_first_query_param_is_read_the_way_parse_qs_reads_it() {
    // The first value of a repeated name wins, as parse_qs's [0] takes it.
    assert_eq!(first_query_param(Some("q=peer&q=gpu-mode"), "q").as_deref(), Some("peer"));
    // A blank value is dropped, so a later non-blank one is the first.
    assert_eq!(first_query_param(Some("q=&q=peer"), "q").as_deref(), Some("peer"));
    // An absent, blank or query-less parameter is None.
    assert_eq!(first_query_param(Some("path=running.md"), "q"), None);
    assert_eq!(first_query_param(Some("q="), "q"), None);
    assert_eq!(first_query_param(None, "q"), None);
    // Percent-decoding: %20 a space, %2F a slash, + a space — the tests' encoded queries.
    assert_eq!(
        first_query_param(Some("q=gpu-mode%20peer"), "q").as_deref(),
        Some("gpu-mode peer")
    );
    assert_eq!(
        first_query_param(Some("path=..%2Fserve%2Fserver.py"), "path").as_deref(),
        Some("../serve/server.py")
    );
    assert_eq!(
        first_query_param(Some("path=%2Fetc%2Fpasswd"), "path").as_deref(),
        Some("/etc/passwd")
    );
    assert_eq!(first_query_param(Some("section=Peer+mode"), "section").as_deref(), Some("Peer mode"));
    // A pair with no '=' carries a blank value, so it is dropped and the search goes on.
    assert_eq!(first_query_param(Some("q&path=a.md"), "path").as_deref(), Some("a.md"));
    // An invalid escape is left as it stands, as Python's unquote does.
    assert_eq!(first_query_param(Some("q=%ZZpeer"), "q").as_deref(), Some("%ZZpeer"));
    // The name itself is decoded before the match.
    assert_eq!(first_query_param(Some("%71=peer"), "q").as_deref(), Some("peer"));
}

/// A path segment keeps its `+`: Python's `_one_model` reads a model name with `unquote`,
/// not `unquote_plus`, so a name's plus signs stand while its `%XX` escapes decode.
#[test]
fn a_path_segment_keeps_its_plus_signs() {
    assert_eq!(path_unquote("llama+3"), "llama+3");
    assert_eq!(path_unquote("qwen%204"), "qwen 4");
    assert_eq!(path_unquote("%ZZbad"), "%ZZbad");
    // The query decoding still reads + a space (the test above pins it; this is the split).
    assert_eq!(percent_decode("Peer+mode"), "Peer mode");
}
