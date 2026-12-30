//! The route tables and routing decisions of `serve/handler.py` — the pure half.
//!
//! These are the pieces of the HTTP handler that are pure functions of the request target and
//! the server's surface: the target normalisation, the per-listener surface decision, the
//! method/family refusals, the CORS header decision, and the page-origin script. They are mirrored
//! here so they can be tested without a socket. The `Handler` class that calls them (the
//! do_GET/do_POST dispatch, the CORS wiring onto responses and preflights, auth, the page and
//! asset serving) lands with the axum wiring; until then every item is staged, which is why this
//! module carries a whole-module dead-code allow (the same staging `docs_api` uses until its
//! routes land). The CORS *config* (`--cors-origin`/`--allowed-host`/`--api-key` into the server
//! state) is not parsed yet, so [`cors_headers`] takes the origin list and the split-page decision
//! as arguments rather than reading them from state.
//!
//! Mirrored against `serve/tests/test_serve_split.py` (the surface split, the page-origin script)
//! and `serve/tests/test_openapi.py` (POST_ONLY_PATHS as the API's covered routes).
// staged: the dispatch wiring in main.rs consumes the surface/target decisions and the 405/501
// refusals, and openapi.py's drift check reads POST_ONLY_PATHS. Until those land every item here
// is referenced only by the tests below.
#![allow(dead_code)]

use serde_json::{json, Value};

/// Routes that answer only a POST. A GET on one is a client that probed the address (a
/// connectivity check from an editor or an HTTP tool) rather than a path that does not exist, so
/// it is told the method, not "not found" (#1220). Mirrors `handler.py`'s `POST_ONLY_PATHS`.
pub const POST_ONLY_PATHS: &[&str] = &[
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/messages",
    "/v1/messages/count_tokens",
    "/v1/responses",
    "/tokenize",
    "/detokenize",
    "/api/v1/generate",
    "/api/extra/generate/stream",
    "/api/extra/tokencount",
];

/// The OpenAI families this server has no route of at all: any path in one — the family or
/// anything under it — is refused as not implemented (501), the same way, rather than as an
/// unknown URL. A family it partly serves is not here (/v1/chat/completions, /v1/completions,
/// /v1/responses, /v1/messages, /v1/models); their unserved subpaths, like stored chat
/// completions, stay unknown URLs. Mirrors `handler.py`'s `NOT_IMPLEMENTED_FAMILIES`.
pub const NOT_IMPLEMENTED_FAMILIES: &[&str] = &[
    "/v1/assistants",
    "/v1/audio",
    "/v1/batches",
    "/v1/chatkit",
    "/v1/containers",
    "/v1/conversations",
    "/v1/embeddings",
    "/v1/evals",
    "/v1/files",
    "/v1/fine-tunes",
    "/v1/fine_tuning",
    "/v1/images",
    "/v1/moderations",
    "/v1/organization",
    "/v1/realtime",
    "/v1/skills",
    "/v1/threads",
    "/v1/uploads",
    "/v1/vector_stores",
    "/v1/videos",
    "/v1/webhooks",
];

/// The model's routes outside /v1/: like /v1/*, a foreign page's POST to one is refused when the
/// server has no API key. Mirrors `handler.py`'s `MODEL_PATHS`.
pub const MODEL_PATHS: &[&str] = &[
    "/tokenize",
    "/detokenize",
    "/apply-template",
    "/api/v1/generate",
    "/api/extra/generate/stream",
    "/api/extra/tokencount",
];

/// Routes that mutate server/model state: they require JSON + same-origin (or a trusted origin)
/// before reading any body, so a form POST from any site cannot control the server. Each maps to
/// the description its same-origin refusal quotes. Mirrors `handler.py`'s `OWN_PAGE_ROUTES`.
pub const OWN_PAGE_ROUTES: &[(&str, &str)] = &[
    ("/api/monitor/clear", "the request monitor can be cleared"),
    ("/sleep", "the model can be put to sleep or woken"),
    ("/wake", "the model can be put to sleep or woken"),
    ("/pause", "the server can be paused and resumed"),
    ("/unload", "the model can be loaded or unloaded"),
    ("/load", "the model can be loaded or unloaded"),
    ("/v1/load", "the model can be loaded or unloaded"),
    ("/v1/unload", "the model can be loaded or unloaded"),
    ("/models/load", "the model can be loaded or unloaded"),
    ("/models/unload", "the model can be loaded or unloaded"),
    ("/api/pricing", "pricing can be changed"),
    ("/api/totals-reset", "totals can be reset"),
    ("/v1/vram", "the VRAM reserve can be changed"),
    ("/v1/trim", "the engine's memory can be trimmed"),
    ("/v1/trace", "a trace dump can be written"),
    ("/v1/cache/clear", "the conversation cache can be emptied"),
    ("/api/salty/propose", "a config change can be proposed"),
    ("/api/salty/save", "the config can be changed"),
    ("/api/config/read", "the config can be read"),
    ("/api/config/check", "a config can be checked"),
    ("/api/config/merge", "a config edit can be merged"),
    ("/api/config/save", "the config can be changed"),
];

/// How soon a request waiting for its turn notices its client left. Mirrors `TURN_POLL_S`.
pub const TURN_POLL_S: f64 = 0.5;
/// The longest a connection may stay silent before its handler gives it up — a per-read deadline,
/// not a total one: a slow client that keeps sending bytes is never cut off. Mirrors `HTTP_BODY_S`.
pub const HTTP_BODY_S: f64 = 60.0;
/// A refusal's drain holds the connection this long for a body that stops arriving. Mirrors
/// `DRAIN_BODY_S`.
pub const DRAIN_BODY_S: f64 = 2.0;

/// Anthropic clients add /v1/messages to their base URL themselves, so a base URL that already
/// ends in /v1 makes them post /v1/v1/messages. These two paths mean the same as the real ones;
/// nothing else is aliased. Mirrors `handler.py`'s `V1_V1_ALIASES`.
pub const V1_V1_ALIASES: &[(&str, &str)] = &[
    ("/v1/v1/messages", "/v1/messages"),
    ("/v1/v1/messages/count_tokens", "/v1/messages/count_tokens"),
];

/// The page's own routes and the model controls that belong to the page: with `--web-port` split
/// from `--port`, these live on the web listener and the API listener answers 404 for them.
/// Mirrors `handler.py`'s `WEB_PATHS`.
pub const WEB_PATHS: &[&str] = &[
    "",
    "/api-monitor",
    "/status",
    "/api/state/stream",
    "/api/logs",
    "/api/logs/stream",
    "/api/monitor",
    "/api/monitor/clear",
    "/api/pricing",
    "/api/totals-reset",
    "/api/docs/search",
    "/api/docs/read",
    "/api/salty/config",
    "/api/salty/propose",
    "/api/salty/save",
    "/api/config/read",
    "/api/config/check",
    "/api/config/merge",
    "/api/config/save",
    "/load",
    "/unload",
    "/sleep",
    "/wake",
    "/pause",
    "/models/load",
    "/models/unload",
    "/v1/load",
    "/v1/unload",
    "/v1/vram",
    "/v1/trim",
    "/v1/trace",
    "/v1/cache/clear",
];

/// Path prefixes that belong to the page (its assets). Mirrors `handler.py`'s `WEB_PREFIXES`.
pub const WEB_PREFIXES: &[&str] = &["/web/", "/fonts/"];

/// The routes that answer on both listeners of split ports: a proxy in front of the API reads the
/// health checks as much as a watcher of the page does. Mirrors `handler.py`'s `BOTH_PATHS`.
pub const BOTH_PATHS: &[&str] = &["/health", "/api/health", "/openapi.json", "/docs", "/redoc"];

/// Which listener of a split-port server this is. `None` (a single socket) answers every route;
/// the API listener answers the client APIs and the web listener the page. Mirrors the `surface`
/// argument `handler.py`'s `make_handler`/`serve` pass to `_serves`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Surface {
    Api,
    Web,
}

/// The OpenAI family `path` belongs to that this server does not implement, or `None`.
/// Segment-wise: `/v1/files` answers for `/v1/files/file-1/content` and not for `/v1/filestore`.
/// Mirrors `handler.py`'s `unimplemented_family`.
pub fn unimplemented_family(path: &str) -> Option<&'static str> {
    NOT_IMPLEMENTED_FAMILIES.iter().copied().find(|family| {
        path == *family
            || path
                .strip_prefix(*family)
                .is_some_and(|rest| rest.starts_with('/'))
    })
}

/// Whether this listener answers `path`: one socket (surface `None`) answers everything; split,
/// the page's own routes answer on the web listener and the client APIs on the API listener, each
/// 404ing the other's. Mirrors `handler.py`'s `_serves`.
pub fn serves(path: &str, surface: Option<Surface>) -> bool {
    let Some(surface) = surface else {
        return true; // one socket answers everything
    };
    if BOTH_PATHS.contains(&path) {
        return true; // the health checks and the docs answer on both
    }
    let web = WEB_PATHS.contains(&path) || WEB_PREFIXES.iter().any(|prefix| path.starts_with(prefix));
    match surface {
        Surface::Web => web,
        Surface::Api => !web,
    }
}

/// The route of a request target: no query, no trailing slash, and a doubled /v1 of the two
/// Anthropic paths undone. Mirrors `handler.py`'s `request_path`.
pub fn request_path<'a>(target: &'a str) -> &'a str {
    let path = target.split('?').next().unwrap_or("");
    let path = path.trim_end_matches('/');
    if let Some(&(_, real)) = V1_V1_ALIASES.iter().find(|(alias, _)| *alias == path) {
        return real; // a 'static str coerces to the target's lifetime
    }
    path
}

/// The description `path`'s same-origin check quotes, or `None` when it is not a state-changing
/// route. Mirrors `handler.py`'s `OWN_PAGE_ROUTES.get`.
pub fn own_page_route(path: &str) -> Option<&'static str> {
    OWN_PAGE_ROUTES
        .iter()
        .find(|(route, _)| *route == path)
        .map(|(_, description)| *description)
}

/// The script that tells a page on the web listener where the client APIs are: the host the
/// browser used for the page (a LAN address, a host name, localhost), or `api_host` when the API
/// listens on an address of its own. Mirrors `handler.py`'s `api_origin_script`. The host is
/// JSON-encoded (so `None` reads as `null` and a string keeps its quotes) with `<` escaped, so a
/// host holding a closing script tag cannot break out of the element.
pub fn api_origin_script(api_host: Option<&str>, api_port: u16) -> Vec<u8> {
    let host = serde_json::to_string(&api_host).expect("a host serialises");
    let host = host.replace('<', "\\u003c");
    format!(
        "<script>window.BT_API_ORIGIN = location.protocol + \"//\" + ({host} || location.hostname) \
         + \":{api_port}/\";</script>\n"
    )
    .into_bytes()
}

/// The answer a path no route claimed gets: a status, a JSON body, and any extra response headers
/// (the 405 carries `Allow: POST`). Mirrors what handler.py's `_json` sends for the tails of
/// `do_GET` and `do_POST`.
pub struct Refusal {
    pub status: u16,
    pub body: Value,
    pub headers: Vec<(&'static str, &'static str)>,
}

/// The 501 body for an OpenAI family this server does not implement, naming the families it does
/// serve. Mirrors handler_pages.py's `PageRoutes._unsupported`.
pub fn unsupported_body(family: &str) -> Value {
    json!({
        "error": {
            "type": "unsupported",
            "param": Value::Null,
            "code": "unsupported_endpoint",
            "message": format!(
                "{family} is not implemented: this server serves /v1/chat/completions, /v1/completions, /v1/responses and /v1/messages"
            ),
        }
    })
}

/// The refusal for a request no route claimed, mirroring the tails of handler.py's `do_GET` and
/// `do_POST`. The method matters and the two differ:
///
/// - an unserved OpenAI family is a 501 naming what the server serves, for either method;
/// - a non-POST on a POST-only route is a 405 naming the method (a GET there is a probe, not a
///   missing path), and any other non-POST unrouted path is a plain 404;
/// - a POST no route claimed gets an unknown `/v1/` path in OpenAI's own shape — a client parses
///   it — and anything else a plain 404.
///
/// `path` is already normalised (see [`request_path`]) and has passed the surface check, so only
/// the method/family refusals remain. The 501 assumes the request is authorised, as handler.py's
/// `_authorized()` gates it; while no API key is set that check always passes, so the 501 is
/// reached directly.
pub fn unrouted(method: &str, path: &str) -> Refusal {
    // An unserved OpenAI family is refused whole, naming what the server does serve, for both
    // methods (handler.py's `unimplemented_family` check is the first of each tail's branches).
    if let Some(family) = unimplemented_family(path) {
        return Refusal { status: 501, body: unsupported_body(family), headers: Vec::new() };
    }
    if method != "POST" {
        // A non-POST on a POST-only route: the method, not "not found" (handler.py do_GET's tail).
        if POST_ONLY_PATHS.contains(&path) {
            return Refusal {
                status: 405,
                body: json!({
                    "error": {
                        "type": "invalid_request_error",
                        "message": format!("{path} answers a POST, not a GET"),
                    }
                }),
                headers: vec![("Allow", "POST")],
            };
        }
        // Any other unrouted path on a non-POST method (handler.py do_GET's final else).
        return Refusal { status: 404, body: json!({"error": {"message": "not found"}}), headers: Vec::new() };
    }
    // A POST no route claimed: an unknown /v1/ path in OpenAI's own shape, which clients parse
    // (handler.py do_POST's tail), and anything else a plain 404.
    if path.starts_with("/v1/") {
        return Refusal {
            status: 404,
            body: json!({
                "error": {
                    "type": "invalid_request_error",
                    "param": Value::Null,
                    "code": "unknown_url",
                    "message": format!("Invalid URL (POST {path})"),
                }
            }),
            headers: Vec::new(),
        };
    }
    Refusal { status: 404, body: json!({"error": {"message": "not found"}}), headers: Vec::new() }
}

/// One character an `Access-Control-Request-Headers` value may hold to be echoed back verbatim:
/// the RFC 7230 token charset with `,` and ` ` added. Mirrors the character class of handler.py's
/// `_CORS_HEADER_RE = re.compile(r"[!#$%&'*+\-.^_`|~0-9A-Za-z, ]+")`.
fn is_cors_header_char(c: char) -> bool {
    matches!(
        c,
        '!' | '#' | '$' | '%' | '&' | '\'' | '*' | '+' | '-' | '.' | '^' | '_' | '`' | '|' | '~'
            | '0'..='9' | 'A'..='Z' | 'a'..='z' | ',' | ' '
    )
}

/// Whether `asked` can be echoed back as an `Access-Control-Allow-Headers` value: one or more
/// characters, all in the token charset. Mirrors handler.py's `_CORS_HEADER_RE.fullmatch(asked)`.
pub fn valid_cors_headers(asked: &str) -> bool {
    !asked.is_empty() && asked.chars().all(is_cors_header_char)
}

/// The default `Access-Control-Allow-Headers` the server advertises when the browser did not ask
/// for specific ones, or asked for something the echo would not survive.
pub const DEFAULT_ALLOW_HEADERS: &str =
    "Authorization, Content-Type, x-api-key, anthropic-version, anthropic-beta";

/// The CORS headers for a request, or `None` when no CORS applies. Mirrors handler.py's `_cors`:
/// headers go out only for a `/v1/` path, and only when the origin is the wildcard or a listed
/// origin (or, on the API listener of split ports, the server's own page — handed in here as
/// `split_page`). The requested headers are echoed back — `*` does not cover Authorization — unless
/// they are empty, oversized, or hold a character the echo would not survive.
///
/// `target` is the raw request target (its query is stripped here, as handler.py does); `origin` is
/// the raw `Origin` header (a trailing `/` is trimmed, as handler.py does); `requested` is the raw
/// `Access-Control-Request-Headers` header; `cors_origins` is the `--cors-origin` list. These ride
/// both preflights (OPTIONS) and ordinary responses, so the caller attaches them on every answer —
/// the same logic serves both, the difference being only which headers the request carries.
pub fn cors_headers(
    target: &str,
    origin: Option<&str>,
    cors_origins: &[String],
    split_page: bool,
    requested: Option<&str>,
) -> Option<Vec<(&'static str, String)>> {
    let path = target.split('?').next().unwrap_or("");
    if !path.starts_with("/v1/") {
        return None;
    }
    let origin = origin.unwrap_or("").trim_end_matches('/');
    let (allow, vary) = if cors_origins.iter().any(|o| o == "*") {
        ("*".to_string(), false)
    } else if !origin.is_empty() && (cors_origins.iter().any(|o| o == origin) || split_page) {
        (origin.to_string(), true)
    } else {
        return None;
    };
    let mut headers: Vec<(&'static str, String)> = Vec::new();
    if vary {
        headers.push(("Vary", "Origin".to_string()));
    }
    headers.push(("Access-Control-Allow-Origin", allow));
    headers.push(("Access-Control-Allow-Methods", "GET, POST, OPTIONS".to_string()));
    // Echo the requested headers: "*" does not cover Authorization.
    let asked = requested.unwrap_or("").trim();
    let allow_headers =
        if asked.is_empty() || asked.chars().count() > 4096 || !valid_cors_headers(asked) {
            DEFAULT_ALLOW_HEADERS
        } else {
            asked
        };
    headers.push(("Access-Control-Allow-Headers", allow_headers.to_string()));
    headers.push(("Access-Control-Max-Age", "600".to_string()));
    headers.push(("Access-Control-Expose-Headers", "X-Request-Id".to_string()));
    Some(headers)
}

/// The 401 for a request that fails the API key check, or `None` when it is authorised. Mirrors
/// handler.py's `_authorized`: with no key set every request passes; with one, the key is the
/// `Authorization: Bearer <key>` token (the scheme matched case-insensitively, the rest trimmed) or
/// the `x-api-key` header, compared the way [`crate::security::key_matches`] compares it. The
/// `_drain_body` + `_json(401, …)` a failed check sends here is the caller's; only the decision is
/// pure.
pub fn unauthorized(
    api_key: &str,
    authorization: Option<&str>,
    api_key_header: Option<&str>,
) -> Option<Refusal> {
    if api_key.is_empty() {
        return None; // no key set: every request is authorised
    }
    // "bearer " is seven ASCII bytes, so byte 7 is a character boundary whenever the prefix matches.
    let given: &[u8] = match authorization {
        Some(auth) if auth.get(..7).is_some_and(|prefix| prefix.eq_ignore_ascii_case("bearer ")) => {
            auth[7..].trim().as_bytes()
        }
        _ => api_key_header.unwrap_or("").as_bytes(),
    };
    if crate::security::key_matches(given, api_key) {
        return None;
    }
    Some(Refusal {
        status: 401,
        body: json!({
            "error": {
                "type": "authentication_error",
                "message": "missing or wrong API key",
            }
        }),
        headers: Vec::new(),
    })
}

/// The content type and cache control an asset route serves for `name`, or None for a 404. Mirrors
/// handler.py's `/fonts/` and `/web/` `do_GET` branches: a name carrying a path separator, a wrong
/// (or missing) extension, or a file that is not there is a 404. `is_file` is the file's existence,
/// which the caller reads from the filesystem; only the decision is pure.
pub fn asset(kind: &str, name: &str, is_file: bool) -> Option<(&'static str, &'static str)> {
    if name.contains('/') || name.contains('\\') || !is_file {
        return None;
    }
    match kind {
        "fonts" if name.ends_with(".woff2") => Some(("font/woff2", "max-age=86400")),
        "web" => Some(match splitext(name) {
            ".css" => ("text/css; charset=utf-8", "no-cache"),
            ".js" => ("text/javascript; charset=utf-8", "no-cache"),
            ".svg" => ("image/svg+xml", "no-cache"),
            ".png" => ("image/png", "no-cache"),
            ".webp" => ("image/webp", "no-cache"),
            _ => return None,
        }),
        _ => None,
    }
}

/// `os.path.splitext`'s extension: the text from the last dot, but only when the file name carries a
/// non-dot character before that dot — a name that is all dots, or whose dots only lead it, has no
/// extension (".css" and "..." have none; "app.css" has ".css"; "a..b" has ".b").
fn splitext(name: &str) -> &str {
    let Some(dot) = name.rfind('.') else {
        return "";
    };
    if name[..dot].chars().any(|c| c != '.') {
        &name[dot..]
    } else {
        ""
    }
}

/// The first value of a query parameter, read the way handler.py's `_salty` reads it out of
/// `parse_qs`: pairs split on `&`, name and value on the first `=`, `+` a space and `%XX`
/// percent-decoded. A blank value is dropped (parse_qs's default), so an absent or empty parameter
/// is `None`; when a name repeats, the first non-blank value wins. `query` is the raw query string
/// of the request target (`None` when it carries none).
pub fn first_query_param(query: Option<&str>, name: &str) -> Option<String> {
    let query = query?;
    for pair in query.split('&') {
        let (raw_name, raw_value) = match pair.split_once('=') {
            Some((name, value)) => (name, value),
            None => (pair, ""),
        };
        if percent_decode(raw_name) != name {
            continue;
        }
        let value = percent_decode(raw_value);
        if !value.is_empty() {
            return Some(value);
        }
        // A blank value is dropped by parse_qs; keep looking for a non-blank one.
    }
    None
}

/// `urllib.parse.unquote`'s decoding of one query component: `+` a space, `%XX` a byte, and an
/// invalid escape left as it stands; the bytes are read as UTF-8 with invalid sequences replaced
/// (parse_qs's `errors="replace"`).
fn percent_decode(text: &str) -> String {
    unquote(text, true)
}

/// A path segment's decoding: Python's `urllib.parse.unquote`, which decodes `%XX` but leaves `+`
/// as it stands — unlike the query-component decoding above, where parse_qs reads `+` a space.
/// handler.py's `_one_model` reads a model name from the path with `unquote`.
pub(crate) fn path_unquote(text: &str) -> String {
    unquote(text, false)
}

fn unquote(text: &str, plus_is_space: bool) -> String {
    let bytes = text.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' if plus_is_space => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                match (bytes[i + 1].is_ascii_hexdigit(), bytes[i + 2].is_ascii_hexdigit()) {
                    (true, true) => {
                        let hi = (bytes[i + 1] as char).to_digit(16).unwrap_or(0);
                        let lo = (bytes[i + 2] as char).to_digit(16).unwrap_or(0);
                        out.push((hi * 16 + lo) as u8);
                        i += 3;
                    }
                    // An invalid escape is left as it stands, as Python's unquote does.
                    _ => {
                        out.push(b'%');
                        i += 1;
                    }
                }
            }
            byte => {
                out.push(byte);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[cfg(test)]
#[path = "../test/test_handler_routes.rs"]
mod tests;
