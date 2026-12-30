#[allow(unused_imports)]
use super::*;

// ------------------------------------------------------------------------------------------------ limits
pub const DOCUMENT_PARTS: [&str; 3] = ["document", "file", "input_file"];
/// One document's bytes after base64.
pub const MAX_DOCUMENT_BYTES: usize = 64 << 20;
/// Pages read from one PDF.
pub const MAX_PAGES: usize = 600;
/// A smaller image on a page without text is decoration, not the page.
pub const MIN_SCAN_PIXELS: usize = 64 * 64;
/// A page with less text is read with its main image too (a stamped scan, a slide).
pub const SPARSE_TEXT: usize = 200;
/// The main image of a page that has some text must be at least this large.
pub const MIN_PICTURE_PIXELS: usize = 512 * 512;
pub(super) const CACHE_ENTRIES: usize = 32;
/// One XML part of an Office file, unpacked.
pub(super) const MAX_PART_BYTES: usize = 64 << 20;
/// All XML parts read from one Office file together, unpacked.
pub(super) const MAX_OFFICE_BYTES: usize = 64 << 20;
/// Archive entries allowed in one Office zip file.
pub(super) const MAX_OFFICE_ENTRIES: usize = 10000;
/// XML parts read from one Office file (guards repeated refs).
pub(super) const MAX_OFFICE_PARTS: usize = 1000;
pub(super) const TEXT_TYPES: [&str; 7] = [
    "application/json",
    "application/xml",
    "application/x-yaml",
    "application/yaml",
    "application/csv",
    "application/javascript",
    "application/x-sh",
];

/// The media types that name an Office file, and the name each is refused as.
pub(super) const OFFICE_WORD: &str = "application/vnd.openxmlformats-officedocument.wordprocessingml.document";
pub(super) const OFFICE_PPT: &str = "application/vnd.openxmlformats-officedocument.presentationml.presentation";
pub(super) const OFFICE_XLS: &str = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet";

pub(super) fn office_label(media: &str) -> Option<&'static str> {
    match media {
        OFFICE_WORD => Some("Word (.docx)"),
        OFFICE_PPT => Some("PowerPoint (.pptx)"),
        OFFICE_XLS => Some("Excel (.xlsx)"),
        _ => None,
    }
}

// The OOXML namespaces the Office readers match on. roxmltree keeps a tag's namespace and local name apart, so a
// tag test is a (namespace, local name) pair rather than ElementTree's `{uri}tag` string.
pub(super) const NS_W: &str = "http://schemas.openxmlformats.org/wordprocessingml/2006/main";
pub(super) const NS_A: &str = "http://schemas.openxmlformats.org/drawingml/2006/main";
pub(super) const NS_S: &str = "http://schemas.openxmlformats.org/spreadsheetml/2006/main";
pub(super) const NS_R: &str = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
pub(super) const NS_PR: &str = "http://schemas.openxmlformats.org/package/2006/relationships";

// ------------------------------------------------------------------------------------------------ entry points
/// Whether `part` is a document part.
pub fn is_document(part: &Value) -> bool {
    part.get("type")
        .and_then(Value::as_str)
        .is_some_and(|kind| DOCUMENT_PARTS.contains(&kind))
}

/// Whether `content` holds a document part.
pub fn has_document(content: &Value) -> bool {
    content
        .as_array()
        .is_some_and(|parts| parts.iter().any(is_document))
}

/// `content` with each document part replaced by its text and image items. A document beside other parts is set
/// off from them by blank lines, so a tool result's caption and the document text stay apart.
pub fn expand_documents(content: &[Value]) -> Result<Vec<Value>, String> {
    let mut out: Vec<Value> = Vec::new();
    for (k, part) in content.iter().enumerate() {
        if !is_document(part) {
            out.push(part.clone());
            continue;
        }
        let mut items = document_items(part)?;
        if !items.is_empty() && items[0].get("type").and_then(Value::as_str) == Some("text") && k > 0 {
            if let Some(text) = text_field(&mut items[0]) {
                text.insert_str(0, "\n\n");
            }
        }
        let last = items.len().saturating_sub(1);
        if !items.is_empty() && items[last].get("type").and_then(Value::as_str) == Some("text")
            && k < content.len() - 1
        {
            if let Some(text) = text_field(&mut items[last]) {
                text.push_str("\n\n");
            }
        }
        out.extend(items);
    }
    Ok(out)
}

/// An item's `"text"` field, for the blank-line separation `expand_documents` adds.
pub(super) fn text_field(item: &mut Value) -> Option<&mut String> {
    match item.get_mut("text") {
        Some(Value::String(text)) => Some(text),
        _ => None,
    }
}

// ------------------------------------------------------------------------------------------------ the part shapes
/// One document part's items, from whichever API shape it arrived in.
pub(super) fn document_items(part: &Value) -> Result<Vec<Value>, String> {
    let kind = part.get("type").and_then(Value::as_str).unwrap_or("");
    if kind == "document" {
        return anthropic(part);
    }
    // Chat Completions nests the fields under "file"; the other shapes carry them on the part itself.
    let spec = if kind == "file" { part.get("file") } else { Some(part) };
    let Some(spec) = spec else {
        return Err(format!("a {kind} part needs a \"file\" object with file_data"));
    };
    if !spec.is_object() {
        return Err(format!("a {kind} part needs a \"file\" object with file_data"));
    }
    let name = or_default(given(spec.get("filename")), "document");
    let want = spec.get("pages").filter(|v| !v.is_null());
    if let Some(file_data) = spec.get("file_data") {
        if is_truthy(file_data) {
            let (media, data) = data_url(file_data, kind)?;
            return read(&data, &media, name, None, want);
        }
    }
    if spec.get("file_id").is_some_and(is_truthy) {
        return Err(format!(
            "{kind}: this server keeps no files, so a file_id cannot be read; send the file's bytes as file_data \
             (a data: URL)"
        ));
    }
    if let Some(file_url) = spec.get("file_url").and_then(Value::as_str).filter(|u| !u.is_empty()) {
        let derived = url_name(file_url);
        let name = or_default(given(spec.get("filename")), &derived);
        let data = fetch(file_url, name)?;
        return read(&data, "", name, None, want);
    }
    Err(format!(
        "a {kind} part needs file_data (a data: URL with the file's bytes) or file_url"
    ))
}

/// An Anthropic `document` block's items.
pub(super) fn anthropic(part: &Value) -> Result<Vec<Value>, String> {
    let Some(src) = part.get("source").filter(|v| v.is_object()) else {
        return Err("a document block needs a source object".to_string());
    };
    let name = or_default(given(part.get("title")), "document");
    let context = part.get("context").and_then(Value::as_str).filter(|c| !c.is_empty());
    let kind_val = src.get("type").unwrap_or(&Value::Null);
    let kind = kind_val.as_str().unwrap_or("");
    if kind == "base64" {
        let media = src.get("media_type");
        if media.is_some_and(|m| !m.is_null() && !m.is_string()) {
            return Err("a document's source.media_type must be a string".to_string());
        }
        let media = media.and_then(Value::as_str).unwrap_or("");
        let data = b64(src.get("data").unwrap_or(&Value::Null), "document source.data")?;
        return read(&data, media, name, context, part.get("pages").filter(|v| !v.is_null()));
    }
    if kind == "text" {
        let Some(data) = src.get("data").and_then(Value::as_str) else {
            return Err("a text document's source.data must be a string".to_string());
        };
        return Ok(vec![text_item(&wrap(name, None, context, &clean(data), ""))]);
    }
    if kind == "content" {
        let body = src.get("content");
        if let Some(body) = body.and_then(Value::as_str) {
            return Ok(vec![text_item(&wrap(name, None, context, body, ""))]);
        }
        let Some(blocks) = body.and_then(Value::as_array) else {
            return Err("a content document's source.content must be a string or a list of blocks".to_string());
        };
        let head = header(name, None, context, None);
        let mut items = vec![text_item(&head)];
        for block in blocks {
            let block_kind = block.get("type").and_then(Value::as_str).unwrap_or("");
            if block_kind == "text" {
                let text = block.get("text");
                if text.is_some_and(|t| !t.is_null() && !t.is_string()) {
                    return Err("a content document's text block must have a string text".to_string());
                }
                let text = text.and_then(Value::as_str).unwrap_or("");
                items.push(text_item(text));
            } else if block_kind == "image" {
                items.push(block.clone());
            } else {
                return Err("a content document holds text and image blocks only".to_string());
            }
        }
        items.push(text_item("\n</document>"));
        return Ok(items);
    }
    if kind == "file" {
        return Err(
            "document: this server keeps no files, so a file_id cannot be read; send the file's bytes as a base64 \
             source"
                .to_string(),
        );
    }
    if kind == "url" {
        let Some(url) = src.get("url").and_then(Value::as_str).filter(|u| !u.is_empty()) else {
            return Err("a url document needs source.url".to_string());
        };
        let derived = url_name(url);
        let name = or_default(given(part.get("title")), &derived);
        let data = fetch(url, name)?;
        return read(&data, "", name, context, part.get("pages").filter(|v| !v.is_null()));
    }
    Err(format!(
        "document source type {} is not supported (base64, text and content are)",
        py_repr(kind_val)
    ))
}

/// `value` as a string, or "" when it is not one (`_given` in `api/documents.py`).
pub(super) fn given(value: Option<&Value>) -> &str {
    value.and_then(Value::as_str).unwrap_or("")
}

/// `value` when it is a non-empty string, else `default` (`x or default` in `api/documents.py`).
pub(super) fn or_default<'a>(value: &'a str, default: &'a str) -> &'a str {
    if value.is_empty() {
        default
    } else {
        value
    }
}

// ------------------------------------------------------------------------------------------------ data: URLs and base64
/// `file_data` as (media type, bytes): a data: URL, or bare base64 as some clients send it.
pub(super) fn data_url(value: &Value, kind: &str) -> Result<(String, Vec<u8>), String> {
    let Some(value) = value.as_str() else {
        return Err(format!("{kind}: file_data must be a string"));
    };
    let Some(caps) = DATA_URL_RE.captures(value) else {
        return Ok((String::new(), b64_str(value, &format!("{kind} file_data"))?));
    };
    let media = caps.get(1).map_or("", |m| m.as_str()).to_string();
    let body = &value[caps.get(0).map_or(value.len(), |m| m.end())..];
    let params: Vec<String> = caps
        .get(2)
        .map_or("", |m| m.as_str())
        .split(';')
        .map(|p| p.trim().to_lowercase())
        .filter(|p| !p.is_empty())
        .collect();
    if params.iter().any(|p| p == "base64") {
        return Ok((media, b64_str(body, &format!("{kind} file_data"))?));
    }
    let raw = unquote_to_bytes(body);
    if raw.len() > MAX_DOCUMENT_BYTES {
        return Err(format!(
            "{kind} file_data: a document is limited to {} MiB",
            MAX_DOCUMENT_BYTES >> 20
        ));
    }
    Ok((media, raw))
}

/// A base64 string as its bytes (`_b64` in `api/documents.py`): line-wrapped base64 is read like an image's.
pub(super) fn b64(value: &Value, what: &str) -> Result<Vec<u8>, String> {
    match value.as_str() {
        Some(value) => b64_str(value, what),
        None => Err(format!("{what} must be a base64 string")),
    }
}

pub(super) fn b64_str(value: &str, what: &str) -> Result<Vec<u8>, String> {
    let cleaned: String = value
        .chars()
        .filter(|c| !matches!(c, ' ' | '\t' | '\r' | '\n' | '\u{0c}' | '\u{0b}'))
        .collect();
    if cleaned.len() > MAX_DOCUMENT_BYTES * 4 / 3 + 4 {
        return Err(format!(
            "{what}: a document is limited to {} MiB",
            MAX_DOCUMENT_BYTES >> 20
        ));
    }
    STANDARD
        .decode(&cleaned)
        .map_err(|_| format!("{what} is not valid base64"))
}

// ------------------------------------------------------------------------------------------------ reading
/// A document's items; `want` (a Basalt extension: "1-5,8") names the PDF pages to read, None all of them.
pub(super) fn read(data: &[u8], media: &str, name: &str, context: Option<&str>, want: Option<&Value>) -> Result<Vec<Value>, String> {
    let media = media.split(';').next().unwrap_or("").trim().to_lowercase();
    let head: Vec<u8> = data
        .iter()
        .take(1024)
        .copied()
        .skip_while(|b| b.is_ascii_whitespace())
        .collect();
    let pdf = head.starts_with(b"%PDF-");
    if media == "application/pdf" || (pdf && (media.is_empty() || media == "application/octet-stream")) {
        if !pdf {
            return Err(format!(
                "document {} is not a PDF (it does not start with %PDF-)",
                repr_str(name)
            ));
        }
        // The parsed result is cached on the bytes' digest so a document resent on every turn parses once; the
        // cache lands with `read_pdf` (it needs the digest).
        let (pages, read_pages, items) = read_pdf(data, name, want)?;
        return Ok(framed(name, pages, read_pages.as_deref(), context, &items));
    }
    if want.is_some() {
        return Err(format!(
            "document {}: pages are named in PDF documents only",
            repr_str(name)
        ));
    }
    let office = if office_label(&media).is_some() || media.is_empty() || media == "application/octet-stream" {
        office_kind(data)?
    } else {
        None
    };
    if let Some(office) = office {
        let (body, count) = read_office(data, name, &office)?;
        return Ok(vec![text_item(&wrap(name, None, context, &body, &count))]);
    }
    if let Some(label) = office_label(&media) {
        return Err(format!(
            "document {} is not a {label} file",
            repr_str(name)
        ));
    }
    if media.starts_with("text/")
        || TEXT_TYPES.contains(&media.as_str())
        || ((media.is_empty() || media == "application/octet-stream") && !pdf)
    {
        let text = decode_utf8_sig(data)
            .map_err(|_| format!("document {} is not UTF-8 text", repr_str(name)))?;
        return Ok(vec![text_item(&wrap(name, None, context, &clean(&text), ""))]);
    }
    Err(format!(
        "document {}: media type {} is not read (PDF, Word, PowerPoint, Excel and text documents are)",
        repr_str(name),
        repr_str(&media)
    ))
}

/// The `(pages, the pages read as named or None for all, items)` for a PDF: a text item per run of text pages
/// and an image item per page read as its image (`_read_pdf` in `api/documents.py`). Items carry page text
/// only; `framed` adds the frame.
pub(super) fn read_pdf(data: &[u8], name: &str, want: Option<&Value>) -> Result<(i64, Option<String>, Vec<Value>), String> {
    let started = std::time::Instant::now();
    // pypdf reads with strict=False; lopdf is lenient, so a plain load matches it.
    let mut doc = pdf_extract::Document::load_mem(data)
        .map_err(|e| format!("document {} could not be read as a PDF: {e}", repr_str(name)))?;
    // pypdf: a PDF that is encrypted and does not open with the empty password is password-protected. A
    // successful empty-password load strips /Encrypt, so `is_encrypted()` here means the empty password failed.
    if doc.is_encrypted() && doc.decrypt("").is_err() {
        return Err(format!("document {} is a password-protected PDF", repr_str(name)));
    }
    let n = doc.get_pages().len() as i64;
    let (chosen, read) = page_list(want, n, name)?;
    if chosen.len() > MAX_PAGES {
        return Err(format!(
            "document {}: {} pages; at most {} are read per document (name the ones to read with \"pages\")",
            repr_str(name),
            chosen.len(),
            MAX_PAGES
        ));
    }
    let mut items: Vec<Value> = Vec::new();
    let mut text: Vec<String> = Vec::new();
    let mut scans = 0usize;
    let mut chars = 0usize;
    for k in chosen {
        let page_no = k + 1; // 1-based: lopdf's page map and the "[page N]" label both count from one
        let body = match pdf_page_text(&doc, page_no) {
            Ok(body) => clean(&body),
            Err(e) => {
                return Err(format!(
                    "document {}: page {} could not be read: {e}",
                    repr_str(name),
                    page_no
                ))
            }
        };
        let body_len = body.chars().count();
        chars += body_len;
        // A page with a full text layer is its text; a page with little or none gives its main image too.
        let image = if body_len >= SPARSE_TEXT {
            None
        } else {
            pdf_scan_of(&doc, page_no, if body.is_empty() { MIN_SCAN_PIXELS } else { MIN_PICTURE_PIXELS })?
        };
        if image.is_none() {
            text.push(if body.is_empty() {
                format!("[page {}: no text]\n", page_no)
            } else {
                format!("[page {}]\n{body}\n", page_no)
            });
            continue;
        }
        scans += 1;
        text.push(if body.is_empty() {
            format!("[page {}: scanned, as an image]\n", page_no)
        } else {
            format!("[page {}, with its image]\n{body}\n", page_no)
        });
        items.push(text_item(&text.join("\n")));
        items.push(json!({"type": "image_url", "image_url": image.unwrap()}));
        text.clear();
    }
    if !text.is_empty() {
        items.push(text_item(&text.join("\n")));
    }
    let read_part = read.as_ref().map(|read| format!(", read {read}")).unwrap_or_default();
    println!(
        "[server] document: {} {n} pages{read_part}, {scans} as images, {chars} chars of text, {:.2}s",
        quoted(name),
        started.elapsed().as_secs_f64()
    );
    Ok((n, read, items))
}

/// One page's text layer (`page_number` is 1-based), laid out the way pypdf lays it out (pdf-extract's
/// plain-text device).
pub(super) fn pdf_page_text(doc: &pdf_extract::Document, page_number: i64) -> Result<String, String> {
    let mut text = String::new();
    let mut output = pdf_extract::PlainTextOutput::new(&mut text);
    pdf_extract::output_doc_page(doc, &mut output, page_number as u32).map_err(|e| e.to_string())?;
    Ok(text)
}

/// The largest embedded image of a page (`page_number` is 1-based) as a data: URL, or None when it has fewer
/// than `min_pixels` (`_scan_of` in `api/documents.py`). A scan's own JPEG bytes go through unchanged;
/// re-encoding the other formats as PNG is a follow-up, so they are skipped for now.
pub(super) fn pdf_scan_of(doc: &pdf_extract::Document, page_number: i64, min_pixels: usize) -> Result<Option<String>, String> {
    let Some(&object_id) = doc.get_pages().get(&(page_number as u32)) else {
        return Ok(None);
    };
    let page = doc.get_dictionary(object_id).map_err(|e| e.to_string())?;
    let Ok(resources) = page.get_deref(b"Resources", doc) else {
        return Ok(None);
    };
    let Ok(resources) = resources.as_dict() else {
        return Ok(None);
    };
    let Ok(xobjects) = resources.get_deref(b"XObject", doc) else {
        return Ok(None);
    };
    let Ok(xobject_dict) = xobjects.as_dict() else {
        return Ok(None);
    };
    // pypdf measures the decoded image; its dimensions are the XObject's /Width and /Height.
    let mut best_pixels = 0usize;
    let mut best: Option<Vec<u8>> = None;
    for (_, obj) in xobject_dict.iter() {
        let Ok((_, obj)) = doc.dereference(obj) else {
            continue;
        };
        let Ok(stream) = obj.as_stream() else {
            continue;
        };
        if stream.dict.get(b"Subtype").and_then(|s| s.as_name()).ok() != Some(&b"Image"[..]) {
            continue;
        }
        let width = stream.dict.get(b"Width").ok().and_then(|w| w.as_i64().ok()).unwrap_or(0).max(0);
        let height = stream.dict.get(b"Height").ok().and_then(|h| h.as_i64().ok()).unwrap_or(0).max(0);
        let pixels = (width as usize).saturating_mul(height as usize);
        if pixels > best_pixels {
            best_pixels = pixels;
            best = Some(stream.content.clone());
        }
    }
    if best_pixels < min_pixels {
        return Ok(None);
    }
    let Some(content) = best else {
        return Ok(None);
    };
    if content.starts_with(&[0xff, 0xd8]) {
        return Ok(Some(format!("data:image/jpeg;base64,{}", STANDARD.encode(&content))));
    }
    Ok(None)
}
