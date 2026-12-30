use super::*;
use std::collections::HashSet;

/// Every `$ref` to a component schema in the document, in the order they appear.
fn collect_refs(node: &Value, seen: &mut Vec<String>) {
    match node {
        Value::Object(map) => {
            if let Some(Value::String(r)) = map.get("$ref") {
                if r.starts_with("#/components/schemas/") {
                    seen.push(r.clone());
                }
            }
            for value in map.values() {
                collect_refs(value, seen);
            }
        }
        Value::Array(items) => {
            for value in items {
                collect_refs(value, seen);
            }
        }
        _ => {}
    }
}

/// The document is a whole OpenAPI 3.1 document: its version, the release version when the
/// engine's build is unknown, the proxy-prefix server, and every `$ref` it names resolving to a
/// schema it carries.
#[test]
fn the_document_is_a_whole_openapi_one() {
    let s = spec(Some("1.2.3"));
    assert_eq!(s["openapi"], "3.1.0");
    assert_eq!(s["info"]["version"], "1.2.3");
    assert_eq!(spec(None)["info"]["version"], "0"); // the release version is the engine's
    assert_eq!(s["servers"], json!([{"url": "./"}]));
    let mut seen = Vec::new();
    collect_refs(&s, &mut seen);
    assert!(!seen.is_empty());
    for r in &seen {
        let name = r.rsplit('/').next().unwrap();
        assert!(s["components"]["schemas"][name].is_object(), "unresolved {r}");
    }
}

/// The drift check: the document's paths are exactly the routes the server answers — its POST
/// routes plus the model list, the server's own figures and the controls. A route added without
/// a word in the document fails this, and so does a document entry for a route it does not answer.
#[test]
fn the_spec_covers_the_routes() {
    let covered: HashSet<&str> = crate::handler_routes::POST_ONLY_PATHS
        .iter()
        .copied()
        .chain([
            "/v1/models", "/v1/models/{model}", "/health", "/metrics", "/props", "/slots", "/status",
            "/v1/status", "/v1/load", "/v1/unload", "/sleep", "/wake", "/pause", "/v1/vram", "/v1/trace",
            "/v1/cache/clear", "/v1/answer_now", "/apply-template",
        ])
        .collect();
    let s = spec(None);
    let documented: HashSet<&str> = s["paths"]
        .as_object()
        .expect("paths is an object")
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(documented, covered);

    // Every operation names itself and says what it answers.
    for (path, ops) in s["paths"].as_object().unwrap() {
        for (method, op) in ops.as_object().unwrap() {
            assert!(op.get("operationId").is_some(), "{method} {path}");
            assert!(op.get("responses").is_some(), "{method} {path}");
        }
    }
    assert!(s["paths"]["/v1/chat/completions"]["post"].is_object());
    assert!(s["paths"]["/v1/models"]["get"].is_object());
}

/// The pages render the spec by a relative URL, so a proxy prefix keeps working: they name
/// `openapi.json`, carry the UI's marker, and never hard-code an address.
#[test]
fn the_pages_render_the_spec_by_a_relative_url() {
    for (kind, marker) in [("/docs", "swagger-ui-bundle"), ("/redoc", "redoc.standalone")] {
        let html = docs_page(kind);
        assert!(html.contains("openapi.json"));
        assert!(html.contains(marker));
        assert!(!html.contains("http://127.0.0.1"));
    }
}

/// The pages pin their CDN assets: an unpkg URL with a version, an SRI integrity hash and
/// `crossorigin`. /docs pins two (the stylesheet and the bundle), /redoc one.
#[test]
fn the_pages_pin_cdn_assets_with_sri() {
    let docs = docs_page("/docs");
    assert!(docs.contains("https://unpkg.com/swagger-ui-dist@5.36.0/swagger-ui.css"));
    assert!(docs.contains("https://unpkg.com/swagger-ui-dist@5.36.0/swagger-ui-bundle.js"));
    assert!(docs.contains(
        "integrity=\"sha384-z/AtSaOHGn5MJ5auAHXUypohywlIWLBZo1jeGmhdpVIbCnFhxAH92cwdV41oyINc\""
    ));
    assert!(docs.contains(
        "integrity=\"sha384-fUpRgC19yPykTqzdrUbdAg8NTiu16NEKf9U12J+IJWCg8/1mEI8f2+PEIz60Wyd+\""
    ));
    assert_eq!(docs.matches("crossorigin=\"anonymous\"").count(), 2);

    let redoc = docs_page("/redoc");
    assert!(redoc.contains("https://unpkg.com/redoc@2.5.4/bundles/redoc.standalone.js"));
    assert!(redoc.contains(
        "integrity=\"sha384-w447zOpYfw/1Tv/5AK9NfHTlQIqE3RVR6KY62jCyy9zNDgO64cMwGGP1Fj0zJVf5\""
    ));
    assert_eq!(redoc.matches("crossorigin=\"anonymous\"").count(), 1);
}

/// The reasoning budget has no request default: sending zero would opt out of the answer reserve.
#[test]
fn chat_reasoning_budget_has_no_request_default() {
    let chat = &spec(None)["components"]["schemas"]["ChatRequest"];
    let budget = &chat["properties"]["reasoning_budget_tokens"];
    assert_eq!(budget["type"], "integer");
    assert!(chat["required"]
        .as_array()
        .unwrap()
        .iter()
        .all(|v| v != "reasoning_budget_tokens"));
    assert!(budget.get("default").is_none());
}

/// The schemas hold what the server accepts: a text part matches ContentPart's branches with an
/// `anyOf` (an `oneOf` would refuse it for matching twice), a completion names its prompt, a
/// chat tool names its function inside "function", and the documented payloads point at the
/// right request schemas.
#[test]
fn the_schemas_hold_what_the_server_accepts() {
    let s = spec(None);
    let schemas = &s["components"]["schemas"];
    assert!(schemas["ContentPart"].get("anyOf").is_some());
    assert!(schemas["ContentPart"].get("oneOf").is_none());
    assert_eq!(schemas["ContentPart"]["anyOf"][0], schemas["TextPart"]);
    let body = |path: &str| {
        s["paths"][path]["post"]["requestBody"]["content"]["application/json"]["schema"]["$ref"]
            .as_str()
            .unwrap()
            .rsplit('/')
            .next()
            .unwrap()
            .to_string()
    };
    assert_eq!(body("/v1/chat/completions"), "ChatRequest");
    assert_eq!(body("/v1/completions"), "CompletionRequest");
    assert_eq!(
        schemas["ChatRequest"]["properties"]["tools"]["items"]["$ref"]
            .as_str()
            .unwrap()
            .rsplit('/')
            .next()
            .unwrap(),
        "ChatTool"
    );
    let chat_tool = &schemas["ChatTool"]["anyOf"];
    let nested = &chat_tool[0];
    let flat = &chat_tool[1];
    assert_eq!(nested["required"], json!(["type", "function"]));
    assert_eq!(nested["properties"]["function"]["required"], json!(["name"]));
    assert_eq!(flat["required"], json!(["name"]));
    assert_eq!(
        schemas["CompletionRequest"]["properties"]["prompt"]["oneOf"][1]["minItems"],
        1
    );
    assert_eq!(
        schemas["CompletionRequest"]["properties"]["prompt"]["oneOf"][1]["maxItems"],
        1
    );
    let content_types: Vec<&str> = schemas["ChatMessage"]["properties"]["content"]["oneOf"]
        .as_array()
        .unwrap()
        .iter()
        .map(|branch| branch["type"].as_str().unwrap())
        .collect();
    assert!(content_types.contains(&"null"));
    assert_eq!(body("/v1/messages/count_tokens"), "CountTokensRequest");
    assert!(schemas["CountTokensRequest"]["required"]
        .as_array()
        .unwrap()
        .iter()
        .all(|v| v != "max_tokens"));
    assert_eq!(s["paths"]["/health"]["get"]["security"], json!([]));
    assert_eq!(
        s["paths"]["/tokenize"]["post"]["responses"]["200"]["content"]["application/json"]["schema"]["$ref"],
        "#/components/schemas/Tokens"
    );
}
