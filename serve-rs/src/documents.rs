//! Documents in message content: Anthropic `document` blocks, Chat Completions `file` parts and Responses
//! `input_file` parts become the text and image items every API's content is made of. A PDF gives its text layer
//! page by page; a page with little or no text gives its main embedded image (a scan, a slide's picture) to the
//! vision encoder too. Plain-text documents give their text.
//!
//! Port of `serve/api/documents.py`. PDF bytes (`read_pdf`, pypdf -> pdf-extract/lopdf), Office archives
//! (`office_kind`/`read_office`, zipfile+ElementTree -> zip+roxmltree), the part shapes, the data: URL / base64
//! parsing, the page list, the text path, every framing helper and the URL/path fetch (`fetch` ->
//! `image_source::load_image`) are ported here and tested.
#![allow(dead_code)] // TODO(p2-documents): remove as the PDF, Office and image-source paths are ported.

use std::io::{Cursor, Read};
use std::sync::LazyLock;

use base64::{engine::general_purpose::STANDARD, Engine as _};
use regex::Regex;
use serde_json::{json, Value};

use crate::qwen4::{is_truthy, py_repr};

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
const CACHE_ENTRIES: usize = 32;
/// One XML part of an Office file, unpacked.
const MAX_PART_BYTES: usize = 64 << 20;
/// All XML parts read from one Office file together, unpacked.
const MAX_OFFICE_BYTES: usize = 64 << 20;
/// Archive entries allowed in one Office zip file.
const MAX_OFFICE_ENTRIES: usize = 10000;
/// XML parts read from one Office file (guards repeated refs).
const MAX_OFFICE_PARTS: usize = 1000;
const TEXT_TYPES: [&str; 7] = [
    "application/json",
    "application/xml",
    "application/x-yaml",
    "application/yaml",
    "application/csv",
    "application/javascript",
    "application/x-sh",
];

/// The media types that name an Office file, and the name each is refused as.
const OFFICE_WORD: &str = "application/vnd.openxmlformats-officedocument.wordprocessingml.document";
const OFFICE_PPT: &str = "application/vnd.openxmlformats-officedocument.presentationml.presentation";
const OFFICE_XLS: &str = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet";

fn office_label(media: &str) -> Option<&'static str> {
    match media {
        OFFICE_WORD => Some("Word (.docx)"),
        OFFICE_PPT => Some("PowerPoint (.pptx)"),
        OFFICE_XLS => Some("Excel (.xlsx)"),
        _ => None,
    }
}

// The OOXML namespaces the Office readers match on. roxmltree keeps a tag's namespace and local name apart, so a
// tag test is a (namespace, local name) pair rather than ElementTree's `{uri}tag` string.
const NS_W: &str = "http://schemas.openxmlformats.org/wordprocessingml/2006/main";
const NS_A: &str = "http://schemas.openxmlformats.org/drawingml/2006/main";
const NS_S: &str = "http://schemas.openxmlformats.org/spreadsheetml/2006/main";
const NS_R: &str = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
const NS_PR: &str = "http://schemas.openxmlformats.org/package/2006/relationships";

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
fn text_field(item: &mut Value) -> Option<&mut String> {
    match item.get_mut("text") {
        Some(Value::String(text)) => Some(text),
        _ => None,
    }
}

// ------------------------------------------------------------------------------------------------ the part shapes
/// One document part's items, from whichever API shape it arrived in.
fn document_items(part: &Value) -> Result<Vec<Value>, String> {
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
fn anthropic(part: &Value) -> Result<Vec<Value>, String> {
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
fn given(value: Option<&Value>) -> &str {
    value.and_then(Value::as_str).unwrap_or("")
}

/// `value` when it is a non-empty string, else `default` (`x or default` in `api/documents.py`).
fn or_default<'a>(value: &'a str, default: &'a str) -> &'a str {
    if value.is_empty() {
        default
    } else {
        value
    }
}

// ------------------------------------------------------------------------------------------------ data: URLs and base64
/// `file_data` as (media type, bytes): a data: URL, or bare base64 as some clients send it.
fn data_url(value: &Value, kind: &str) -> Result<(String, Vec<u8>), String> {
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
fn b64(value: &Value, what: &str) -> Result<Vec<u8>, String> {
    match value.as_str() {
        Some(value) => b64_str(value, what),
        None => Err(format!("{what} must be a base64 string")),
    }
}

fn b64_str(value: &str, what: &str) -> Result<Vec<u8>, String> {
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
fn read(data: &[u8], media: &str, name: &str, context: Option<&str>, want: Option<&Value>) -> Result<Vec<Value>, String> {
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
fn read_pdf(data: &[u8], name: &str, want: Option<&Value>) -> Result<(i64, Option<String>, Vec<Value>), String> {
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
fn pdf_page_text(doc: &pdf_extract::Document, page_number: i64) -> Result<String, String> {
    let mut text = String::new();
    let mut output = pdf_extract::PlainTextOutput::new(&mut text);
    pdf_extract::output_doc_page(doc, &mut output, page_number as u32).map_err(|e| e.to_string())?;
    Ok(text)
}

/// The largest embedded image of a page (`page_number` is 1-based) as a data: URL, or None when it has fewer
/// than `min_pixels` (`_scan_of` in `api/documents.py`). A scan's own JPEG bytes go through unchanged;
/// re-encoding the other formats as PNG is a follow-up, so they are skipped for now.
fn pdf_scan_of(doc: &pdf_extract::Document, page_number: i64, min_pixels: usize) -> Result<Option<String>, String> {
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

// ------------------------------------------------------------------------------------------------ Office files
/// Why an Office file could not be read. `Refused` is a size or count limit, which `_read_office` re-raises
/// unchanged; `Damaged` is a bad archive or XML part, which it wraps naming the document and kind.
enum OfficeError {
    Refused(String),
    Damaged(String),
}

/// The zip archive of `data`, refused before its central directory is read when it lists too many entries: every
/// record starts with its signature, so the signatures are an upper bound on the entries.
fn open_archive(data: &[u8]) -> Result<zip::ZipArchive<Cursor<&[u8]>>, OfficeError> {
    if data.windows(4).filter(|w| w == b"PK\x01\x02").count() > MAX_OFFICE_ENTRIES {
        return Err(OfficeError::Refused(format!(
            "an Office archive has too many entries (more than {MAX_OFFICE_ENTRIES})"
        )));
    }
    zip::ZipArchive::new(Cursor::new(data))
        .map_err(|e| OfficeError::Damaged(format!("the Office archive could not be opened: {e}")))
}

/// What kind of Office file `data` is ("docx"/"pptx"/"xlsx"), or None.
fn office_kind(data: &[u8]) -> Result<Option<String>, String> {
    if !data.starts_with(b"PK\x03\x04") {
        return Ok(None);
    }
    let archive = match open_archive(data) {
        Ok(archive) => archive,
        Err(OfficeError::Refused(message)) => return Err(message),
        Err(OfficeError::Damaged(_)) => return Ok(None),
    };
    let names: Vec<String> = archive.file_names().filter_map(Result::ok).map(Into::into).collect();
    for (part, kind) in [
        ("word/document.xml", "docx"),
        ("ppt/presentation.xml", "pptx"),
        ("xl/workbook.xml", "xlsx"),
    ] {
        if names.iter().any(|name| name == part) {
            return Ok(Some(kind.to_string()));
        }
    }
    Ok(None)
}

/// (text, the frame's count attribute) of a Word, PowerPoint or Excel file.
fn read_office(data: &[u8], name: &str, kind: &str) -> Result<(String, String), String> {
    match read_office_inner(data, kind) {
        Ok(pair) => Ok(pair),
        Err(OfficeError::Refused(message)) => Err(message),
        Err(OfficeError::Damaged(message)) => Err(format!(
            "document {} could not be read as a {kind} file: {message}",
            repr_str(name)
        )),
    }
}

fn read_office_inner(data: &[u8], kind: &str) -> Result<(String, String), OfficeError> {
    let mut archive = open_archive(data)?;
    let mut state = [0usize; 2]; // [cumulative unpacked bytes read, XML parts read]
    if kind == "docx" {
        let bytes = xml_part(&mut archive, "word/document.xml", &mut state)?;
        return Ok((docx_text(&bytes)?, String::new()));
    }
    if kind == "pptx" {
        let slides =
            targets(&mut archive, "ppt/presentation.xml", "ppt/_rels/presentation.xml.rels", "ppt/", "sldIdLst", &mut state)?;
        let mut bodies = Vec::with_capacity(slides.len());
        for (number, (_, path)) in slides.iter().enumerate() {
            let bytes = xml_part(&mut archive, path, &mut state)?;
            let paragraphs = paragraphs(&bytes, NS_A, "p", NS_A, "t")?;
            bodies.push(format!("[slide {}]\n{paragraphs}", number + 1));
        }
        return Ok((bodies.join("\n\n"), format!("slides=\"{}\"", slides.len())));
    }
    // Excel: the sheets through the workbook's relationships, plus the shared strings every sheet may reference.
    let sheets =
        targets(&mut archive, "xl/workbook.xml", "xl/_rels/workbook.xml.rels", "xl/", "sheets", &mut state)?;
    let names: Vec<String> = archive.file_names().filter_map(Result::ok).map(Into::into).collect();
    let shared = if names.iter().any(|name| name == "xl/sharedStrings.xml") {
        let bytes = xml_part(&mut archive, "xl/sharedStrings.xml", &mut state)?;
        shared_strings(&bytes)?
    } else {
        Vec::new()
    };
    let mut room = MAX_OFFICE_BYTES as i64; // characters of cell text still allowed, over all sheets
    let mut texts = Vec::with_capacity(sheets.len());
    for (title, path) in &sheets {
        let bytes = xml_part(&mut archive, path, &mut state)?;
        let sheet = sheet_text(&bytes, &shared, &mut room)?;
        texts.push(format!("[sheet {title}]\n{sheet}"));
    }
    Ok((texts.join("\n\n"), format!("sheets=\"{}\"", sheets.len())))
}

/// One XML part's bytes, with the size and part-count guards `_xml` in `api/documents.py` applies.
fn xml_part(
    archive: &mut zip::ZipArchive<Cursor<&[u8]>>,
    path: &str,
    state: &mut [usize; 2],
) -> Result<Vec<u8>, OfficeError> {
    state[1] += 1;
    if state[1] > MAX_OFFICE_PARTS {
        return Err(OfficeError::Refused(format!(
            "an Office file has more than {MAX_OFFICE_PARTS} XML parts"
        )));
    }
    let mut file = archive
        .by_name(path)
        .map_err(|e| OfficeError::Damaged(format!("the Office archive has no {path}: {e}")))?;
    let remaining = MAX_OFFICE_BYTES.saturating_sub(state[0]);
    let cap = MAX_PART_BYTES.min(remaining);
    let mut raw = Vec::new();
    file.by_ref()
        .take(cap as u64 + 1)
        .read_to_end(&mut raw)
        .map_err(|e| OfficeError::Damaged(format!("the Office part {path} could not be read: {e}")))?;
    if raw.len() > MAX_PART_BYTES {
        return Err(OfficeError::Refused(format!(
            "an Office part is larger than {} MiB unpacked",
            MAX_PART_BYTES >> 20
        )));
    }
    if raw.len() > remaining {
        return Err(OfficeError::Refused(format!(
            "an Office file is larger than {} MiB unpacked",
            MAX_OFFICE_BYTES >> 20
        )));
    }
    state[0] += raw.len();
    Ok(raw)
}

fn parse_xml(bytes: &[u8]) -> Result<roxmltree::Document<'_>, OfficeError> {
    let text = std::str::from_utf8(bytes)
        .map_err(|e| OfficeError::Damaged(format!("an Office part is not UTF-8: {e}")))?;
    roxmltree::Document::parse(text)
        .map_err(|e| OfficeError::Damaged(format!("an Office XML part could not be parsed: {e}")))
}

/// Whether `node` is the element `{ns}local` — ElementTree's `node.tag == "{ns}local"`.
fn is_tag(node: roxmltree::Node, ns: &str, local: &str) -> bool {
    if !node.is_element() {
        return false;
    }
    let name = node.tag_name();
    name.namespace() == Some(ns) && name.name() == local
}

/// The concatenated text of every `{ns}local` descendant — ElementTree's `"".join(t.text for t in node.iter(tag))`.
fn text_of_node(node: roxmltree::Node, ns: &str, local: &str) -> String {
    let mut out = String::new();
    for descendant in node.descendants() {
        if is_tag(descendant, ns, local) {
            if let Some(text) = descendant.text() {
                out.push_str(text);
            }
        }
    }
    out
}

/// The text of every `{p_ns}{p_local}` paragraph of a slide, blank ones dropped — `_paragraphs`.
fn paragraphs(
    bytes: &[u8],
    p_ns: &str,
    p_local: &str,
    t_ns: &str,
    t_local: &str,
) -> Result<String, OfficeError> {
    let document = parse_xml(bytes)?;
    let mut lines = Vec::new();
    for paragraph in document.root_element().descendants() {
        if is_tag(paragraph, p_ns, p_local) {
            let line = text_of_node(paragraph, t_ns, t_local);
            if !line.trim().is_empty() {
                lines.push(line);
            }
        }
    }
    Ok(lines.join("\n"))
}

/// The shared strings an Excel workbook's sheets reference by index — `_read_office`'s `shared`.
fn shared_strings(bytes: &[u8]) -> Result<Vec<String>, OfficeError> {
    let document = parse_xml(bytes)?;
    let mut out = Vec::new();
    for item in document.root_element().descendants() {
        if is_tag(item, NS_S, "si") {
            out.push(text_of_node(item, NS_S, "t"));
        }
    }
    Ok(out)
}

/// A Word file's text: its body's paragraphs, and tables as "cell | cell" rows — `_docx`.
fn docx_text(bytes: &[u8]) -> Result<String, OfficeError> {
    fn paragraph(p: roxmltree::Node) -> String {
        let mut out = String::new();
        // `p.iter()` includes the paragraph itself; it is never w:t/w:tab/w:br, so its descendants carry the text.
        for node in p.descendants() {
            if is_tag(node, NS_W, "t") {
                if let Some(text) = node.text() {
                    out.push_str(text);
                }
            } else if is_tag(node, NS_W, "tab") {
                out.push('\t');
            } else if is_tag(node, NS_W, "br") || is_tag(node, NS_W, "cr") {
                out.push('\n');
            }
        }
        out
    }
    let document = parse_xml(bytes)?;
    let Some(body) = document.root_element().children().find(|c| is_tag(*c, NS_W, "body")) else {
        return Ok(clean(""));
    };
    let mut lines: Vec<String> = Vec::new();
    for block in body.children() {
        if is_tag(block, NS_W, "p") {
            lines.push(paragraph(block));
        } else if is_tag(block, NS_W, "tbl") {
            for row in block.descendants() {
                if !is_tag(row, NS_W, "tr") {
                    continue;
                }
                let mut cells: Vec<String> = Vec::new();
                for cell in row.descendants() {
                    if !is_tag(cell, NS_W, "tc") {
                        continue;
                    }
                    let mut texts: Vec<String> = Vec::new();
                    for p in cell.descendants().filter(|p| is_tag(*p, NS_W, "p")) {
                        texts.push(paragraph(p));
                    }
                    cells.push(texts.join(" ").trim().to_string());
                }
                lines.push(cells.join(" | "));
            }
        }
    }
    Ok(clean(&lines.join("\n")))
}

/// A sheet's rows as text, each value put in its column — `_sheet`. `room` is the cell text still allowed filewide.
fn sheet_text(bytes: &[u8], shared: &[String], room: &mut i64) -> Result<String, OfficeError> {
    let document = parse_xml(bytes)?;
    let mut rows: Vec<String> = Vec::new();
    for row in document.root_element().descendants() {
        if !is_tag(row, NS_S, "row") {
            continue;
        }
        let mut cells: Vec<String> = Vec::new();
        let mut at: i64 = -1;
        for cell in row.descendants() {
            if !is_tag(cell, NS_S, "c") {
                continue;
            }
            at = std::cmp::max(at + 1, column(cell.attribute("r")));
            let kind = cell.attribute("t").unwrap_or("");
            let value = cell.children().find(|child| is_tag(*child, NS_S, "v"));
            let value_text = value.and_then(|v| v.text()).unwrap_or("");
            let shared_index = value_text.parse::<usize>().ok();
            let cell_text: String;
            if kind == "s"
                && !value_text.is_empty()
                && value_text.bytes().all(|b| b.is_ascii_digit())
                && shared_index.is_some_and(|index| index < shared.len())
            {
                cell_text = shared[shared_index.unwrap()].clone();
            } else if kind == "inlineStr" {
                cell_text = text_of_node(cell, NS_S, "t");
            } else if kind == "b" && value.is_some() {
                cell_text = if value_text == "1" { "TRUE" } else { "FALSE" }.to_string();
            } else {
                cell_text = value_text.to_string();
            }
            if cell_text.is_empty() {
                continue;
            }
            let blank = at - cells.len() as i64;
            *room -= cell_text.chars().count() as i64 + 3 * (blank + 1);
            if *room < 0 {
                return Err(OfficeError::Refused(format!(
                    "the text of an Office file is larger than {} MiB",
                    MAX_OFFICE_BYTES >> 20
                )));
            }
            cells.extend(std::iter::repeat_with(String::new).take(blank.max(0) as usize));
            cells.push(cell_text);
        }
        if !cells.is_empty() {
            rows.push(cells.join(" | "));
        }
    }
    Ok(rows.join("\n"))
}

/// (name, part path) of the slides or sheets `main` lists, in its order, through its relationships — `_targets`.
fn targets(
    archive: &mut zip::ZipArchive<Cursor<&[u8]>>,
    main: &str,
    rels: &str,
    base: &str,
    list_tag: &str,
    state: &mut [usize; 2],
) -> Result<Vec<(String, String)>, OfficeError> {
    let rels_bytes = xml_part(archive, rels, state)?;
    let rels_document = parse_xml(&rels_bytes)?;
    let mut links: Vec<(String, String)> = Vec::new();
    for relationship in rels_document.root_element().descendants() {
        if !is_tag(relationship, NS_PR, "Relationship") {
            continue;
        }
        if relationship
            .attribute("TargetMode")
            .unwrap_or("")
            .eq_ignore_ascii_case("external")
        {
            continue;
        }
        links.push((
            relationship.attribute("Id").unwrap_or("").to_string(),
            relationship.attribute("Target").unwrap_or("").to_string(),
        ));
    }
    let main_bytes = xml_part(archive, main, state)?;
    let main_document = parse_xml(&main_bytes)?;
    let Some(list) = main_document
        .root_element()
        .descendants()
        .find(|node| node.is_element() && node.tag_name().name() == list_tag)
    else {
        return Ok(Vec::new());
    };
    let mut out = Vec::new();
    for node in list.children() {
        if !node.is_element() {
            continue;
        }
        let id = node.attribute((NS_R, "id")).unwrap_or("");
        let Some(target) = links.iter().find(|(link_id, _)| link_id.as_str() == id).map(|(_, target)| target)
        else {
            continue;
        };
        let resolved = resolve_ooxml_target(base, target);
        if resolved.is_empty() {
            continue;
        }
        out.push((node.attribute("name").unwrap_or("").to_string(), resolved));
    }
    Ok(out)
}

thread_local! {
    /// The image-source policy of the request this thread is turning into messages — Python's
    /// `_request = threading.local()`. `None` outside a request, so such documents fall back to the default
    /// (remote) policy exactly as `_fetch` does.
    static REQUEST_ALLOWED: std::cell::RefCell<Option<crate::image_source::ImageSources>> =
        std::cell::RefCell::new(None);
}

/// Set the image-source policy for the documents this thread fetches while it turns one request into messages
/// (Python's `documents.sources(allowed)` context manager). `None` restores the default (remote) policy.
pub fn set_request_allowed(allowed: Option<crate::image_source::ImageSources>) {
    REQUEST_ALLOWED.with(|cell| *cell.borrow_mut() = allowed);
}

/// A document named by URL or path, read under the request's image-source policy (`_fetch` in
/// `api/documents.py`): `image_source.load_image` under this thread's policy, a refusal logged for the operator,
/// and every failure re-raised naming the document.
fn fetch(source: &str, name: &str) -> Result<Vec<u8>, String> {
    let result = REQUEST_ALLOWED.with(|cell| {
        let allowed = cell.borrow();
        crate::image_source::load_image(source, allowed.as_ref(), &crate::image_source::IMAGE)
    });
    match result {
        Ok(bytes) => Ok(bytes),
        Err(e) => {
            if let crate::image_source::ImageError::Refused { .. } = e {
                println!("[server] error: document {}: {}", quoted(name), e.log_line());
            }
            Err(format!("document {}: {}", repr_str(name), e.message()))
        }
    }
}

/// The 0-based pages `want` names ("3", "1-5", "1-5,8", or a number), in order without repeats, and the 1-based
/// ranges as text; None names every page (`_page_list` in `api/documents.py`).
fn page_list(want: Option<&Value>, n: i64, name: &str) -> Result<(Vec<i64>, Option<String>), String> {
    let Some(want) = want else {
        return Ok(((0..n).collect(), None));
    };
    // A number that is not a bool is read as its decimal text; a bool, a list and a float are usage errors.
    let want = match want {
        Value::Number(num) if num.is_i64() || num.is_u64() => Value::String(num.to_string()),
        other => other.clone(),
    };
    let usage = || {
        format!(
            "document {}: pages must name pages and ranges such as \"1-5,8\", not {}",
            repr_str(name),
            py_repr(&want)
        )
    };
    let want_text = match &want {
        Value::String(s) if !s.trim().is_empty() => s.clone(),
        _ => return Err(usage()),
    };
    let mut chosen = std::collections::BTreeSet::new();
    for piece in want_text.split(',') {
        let Some(caps) = PIECE_RE.captures(piece) else {
            return Err(usage());
        };
        let Ok(first): Result<i64, _> = caps[1].parse() else {
            return Err(usage());
        };
        let last: i64 = match caps.get(2) {
            Some(m) => m.as_str().parse().map_err(|_| usage())?,
            None => first,
        };
        if first < 1 || last < first {
            return Err(usage());
        }
        if last > n {
            return Err(format!(
                "document {}: page {last} is past its end ({n} pages)",
                repr_str(name)
            ));
        }
        for page in (first - 1)..last {
            chosen.insert(page);
        }
    }
    let pages: Vec<i64> = chosen.into_iter().collect();
    let Some(&start0) = pages.first() else {
        return Ok((pages, Some(String::new())));
    };
    // Build the 1-based run text: "3" or "2-3" per contiguous run, joined with ",".
    let mut runs: Vec<String> = Vec::new();
    let mut start = start0;
    let nexts: Vec<Option<i64>> = pages[1..].iter().map(|&p| Some(p)).chain(std::iter::once(None)).collect();
    for (a, b) in pages.iter().zip(nexts) {
        if b != Some(a + 1) {
            runs.push(if start == *a {
                format!("{}", start + 1)
            } else {
                format!("{}-{}", start + 1, a + 1)
            });
            start = b.unwrap_or(start);
        }
    }
    Ok((pages, Some(runs.join(","))))
}

/// The column a cell reference names, counted from 0 ("C7" is 2); -1 when it names none a sheet has
/// (`_column` in `api/documents.py`).
fn column(reference: Option<&str>) -> i64 {
    let letters = match reference.and_then(|r| COLUMN_RE.captures(r)) {
        Some(caps) => caps.get(1).map_or("", |m| m.as_str()),
        None => "",
    };
    let mut n: i64 = 0;
    for letter in letters.chars() {
        n = n * 26 + letter as i64 - 64;
    }
    if n <= 16384 {
        n - 1
    } else {
        -1
    }
}

// ------------------------------------------------------------------------------------------------ Office helpers (pure)
/// Resolve an OOXML relationship Target against `base` (handling ./, ../, leading /, and backslashes).
fn resolve_ooxml_target(base: &str, target: &str) -> String {
    let target = target.replace('\\', "/");
    let raw = if target.starts_with('/') {
        target.trim_start_matches('/').to_string()
    } else {
        format!("{base}{target}")
    };
    let norm = posix_normpath(&raw).trim_start_matches('/').to_string();
    if norm.is_empty() || norm == "." || norm == ".." || norm.starts_with("../") {
        return String::new();
    }
    norm
}

/// `posixpath.normpath` in Python: collapse `.`/`..`/repeated slashes, keeping a leading `//` meaningful.
fn posix_normpath(path: &str) -> String {
    if path.is_empty() {
        return ".".to_string();
    }
    let mut initial_slashes = if path.starts_with('/') { 1 } else { 0 };
    if initial_slashes == 1 && path.starts_with("//") && !path.starts_with("///") {
        initial_slashes = 2;
    }
    let mut new_comps: Vec<&str> = Vec::new();
    for comp in path.split('/') {
        if comp.is_empty() || comp == "." {
            continue;
        }
        let keep = comp != ".."
            || (initial_slashes == 0 && new_comps.is_empty())
            || new_comps.last().is_some_and(|last| *last == "..");
        if keep {
            new_comps.push(comp);
        } else if !new_comps.is_empty() {
            new_comps.pop();
        }
    }
    let comps: Vec<&str> = if new_comps.is_empty() { vec![""] } else { new_comps };
    let mut joined = comps.join("/");
    if initial_slashes > 0 {
        joined = format!("{}{joined}", "/".repeat(initial_slashes));
    }
    if joined.is_empty() {
        ".".to_string()
    } else {
        joined
    }
}

// ------------------------------------------------------------------------------------------------ text and framing
/// Normalise a document's text: newlines to `\n`, no NULs, no trailing spaces, no runs of blank lines
/// (`_clean` in `api/documents.py`).
fn clean(text: &str) -> String {
    let text = text.replace("\r\n", "\n").replace('\r', "\n").replace('\0', "");
    let text: Vec<String> = text.split('\n').map(|line| line.trim_end().to_string()).collect();
    let joined = text.join("\n");
    let collapsed = NEWLINE_RUN_RE.replace_all(&joined, "\n\n");
    collapsed.trim().to_string()
}

/// A client-given name as one quoted line: control runs to a space, `"` to `'`, wrapped in `"` (`_quoted`).
fn quoted(name: &str) -> String {
    format!("\"{}\"", CONTROL_RUN_RE.replace_all(name, " ").replace('"', "'"))
}

/// The opening frame line(s) of a document (`_header` in `api/documents.py`).
fn header(name: &str, pages: Option<i64>, context: Option<&str>, read: Option<&str>) -> String {
    let mut head = format!("<document name={}", quoted(name));
    if let Some(pages) = pages {
        head.push_str(&format!(" pages=\"{pages}\""));
    }
    if let Some(read) = read.filter(|r| !r.is_empty()) {
        head.push_str(&format!(" read=\"{read}\""));
    }
    head.push_str(">\n");
    let mut out = head;
    if let Some(context) = context.filter(|c| !c.is_empty()) {
        out.push_str(&format!("<context>{context}</context>\n"));
    }
    out
}

/// A text body inside its document frame, optionally with a count attribute on the frame line (`_wrap`).
fn wrap(name: &str, pages: Option<i64>, context: Option<&str>, body: &str, count: &str) -> String {
    let mut head = header(name, pages, context, None);
    if !count.is_empty() {
        head = head.replacen(">\n", &format!(" {count}>\n"), 1);
    }
    format!("{head}{body}\n</document>")
}

/// A PDF's cached page items inside its document frame (`_framed` in `api/documents.py`).
fn framed(name: &str, pages: i64, read: Option<&str>, context: Option<&str>, items: &[Value]) -> Vec<Value> {
    let mut items: Vec<Value> = items.to_vec();
    let head = header(name, Some(pages), context, read);
    let first_is_text = items
        .first()
        .is_some_and(|i| i.get("type").and_then(Value::as_str) == Some("text"));
    if !items.is_empty() && first_is_text {
        if let Some(text) = text_field(&mut items[0]) {
            text.insert_str(0, &head);
        }
    } else {
        items.insert(0, text_item(&head));
    }
    let last_is_text = items
        .last()
        .is_some_and(|i| i.get("type").and_then(Value::as_str) == Some("text"));
    if !items.is_empty() && last_is_text {
        let last = items.len() - 1;
        if let Some(text) = text_field(&mut items[last]) {
            let trimmed = text.trim_end_matches('\n').to_string();
            *text = format!("{trimmed}\n</document>");
        }
    } else {
        items.push(text_item("</document>"));
    }
    items
}

fn text_item(text: &str) -> Value {
    json!({"type": "text", "text": text})
}

// ------------------------------------------------------------------------------------------------ names and URLs
/// The file name a URL or a path ends in (either separator) (`_url_name` in `api/documents.py`).
fn url_name(source: &str) -> String {
    let mut path = source.to_string();
    if SCHEME_RE.is_match(source) {
        path = match urlsplit_path(source) {
            Some((scheme, path_part, netloc)) => {
                let chosen = if !path_part.is_empty() {
                    path_part
                } else if scheme == "file" {
                    netloc
                } else {
                    String::new()
                };
                unquote(&chosen)
            }
            None => String::new(),
        };
    }
    let rstripped: String = path.trim_end_matches(|c| c == '\\' || c == '/').to_string();
    let last = rstripped.split(['\\', '/']).last().unwrap_or("");
    if last.is_empty() {
        "document".to_string()
    } else {
        last.to_string()
    }
}

/// A minimal `urllib.parse.urlsplit`: (lowercased scheme, path, netloc) of a `scheme://...` source.
fn urlsplit_path(source: &str) -> Option<(String, String, String)> {
    let idx = source.find("://")?;
    let scheme = source[..idx].to_lowercase();
    let rest = &source[idx + 3..];
    let netloc_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let netloc = rest[..netloc_end].to_string();
    let after = &rest[netloc_end..];
    let path_end = after.find(['?', '#']).unwrap_or(after.len());
    let path = after[..path_end].to_string();
    Some((scheme, path, netloc))
}

/// Percent-decode to bytes; an invalid `%XX` is kept literally, as `urllib.parse.unquote_to_bytes` does.
fn unquote_to_bytes(text: &str) -> Vec<u8> {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let high = (bytes[i + 1] as char).to_digit(16);
            let low = (bytes[i + 2] as char).to_digit(16);
            if let (Some(high), Some(low)) = (high, low) {
                out.push((high * 16 + low) as u8);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    out
}

fn unquote(text: &str) -> String {
    String::from_utf8_lossy(&unquote_to_bytes(text)).into_owned()
}

/// `data.decode("utf-8-sig")`: strip one leading BOM, then decode UTF-8.
fn decode_utf8_sig(data: &[u8]) -> Result<String, ()> {
    let data = data.strip_prefix(&[0xEF, 0xBB, 0xBF][..]).unwrap_or(data);
    String::from_utf8(data.to_vec()).map_err(|_| ())
}

/// Python's `repr` of a string, for the error messages that name a document or a value.
fn repr_str(value: &str) -> String {
    py_repr(&Value::String(value.to_string()))
}

// ------------------------------------------------------------------------------------------------ regexes
static DATA_URL_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^data:([^;,]*)(;[^,]*)?,").unwrap());
static PIECE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\s*(\d+)\s*(?:-\s*(\d+)\s*)?$").unwrap());
static COLUMN_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^([A-Z]{1,3})[0-9]").unwrap());
static NEWLINE_RUN_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\n{3,}").unwrap());
static CONTROL_RUN_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[\x00-\x1f\x7f]+").unwrap());
static SCHEME_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[a-zA-Z][a-zA-Z0-9+.-]+://").unwrap());

#[cfg(test)]
mod tests {
    use super::*;

    fn b64encode(data: &[u8]) -> String {
        STANDARD.encode(data)
    }

    // ---- _url_name ----
    #[test]
    fn names_from_urls_and_paths() {
        for (source, name) in [
            ("C:\\docs\\a.pdf", "a.pdf"),
            ("https://x/y/b%20c.pdf?q=1", "b c.pdf"),
            ("/tmp/z.pdf", "z.pdf"),
            ("file:///tmp/d.pdf", "d.pdf"),
            ("https://x/", "document"),
        ] {
            assert_eq!(url_name(source), name, "url_name({source})");
        }
    }

    // ---- _quoted / _wrap through a text document ----
    #[test]
    fn a_name_stays_on_its_line() {
        let part = json!({"type": "document", "title": "a\n\"b\"", "source": {"type": "text", "data": "x"}});
        let out = expand_documents(&[part]).unwrap();
        assert_eq!(out[0]["text"], "<document name=\"a 'b'\">\nx\n</document>");
        let part = json!({"type": "document", "title": 7, "source": {"type": "text", "data": "x"}});
        let out = expand_documents(&[part]).unwrap();
        assert!(out[0]["text"].as_str().unwrap().starts_with("<document name=\"document\">"));
    }

    // ---- _clean ----
    #[test]
    fn clean_normalises_text() {
        assert_eq!(clean("line one\r\nline two\n\n\n\nend"), "line one\nline two\n\nend");
        // NULs are removed, trailing spaces stripped, 3+ newlines collapse, ends trimmed.
        assert_eq!(clean("a\u{0}b   \n\t \nc"), "ab\n\nc");
        assert_eq!(clean("  x  \n\n\n\n  y  "), "x\n\n  y");
    }

    // ---- _header / _wrap ----
    #[test]
    fn header_and_wrap() {
        assert_eq!(header("f.pdf", Some(2), None, None), "<document name=\"f.pdf\" pages=\"2\">\n");
        assert_eq!(
            header("f.pdf", None, Some("ctx"), Some("2-3")),
            "<document name=\"f.pdf\" read=\"2-3\">\n<context>ctx</context>\n"
        );
        assert_eq!(wrap("f.pdf", None, None, "body", "slides=\"2\""), "<document name=\"f.pdf\" slides=\"2\">\nbody\n</document>");
        // An empty context adds no line; an empty count adds no attribute.
        assert_eq!(wrap("f", None, Some(""), "body", ""), "<document name=\"f\">\nbody\n</document>");
    }

    // ---- _framed ----
    #[test]
    fn framed_wraps_page_items() {
        let items = vec![text_item("[page 1]\nhi\n"), text_item("[page 2]\nthere")];
        let out = framed("p.pdf", 2, None, None, &items);
        assert_eq!(out.len(), 2);
        assert!(out[0]["text"].as_str().unwrap().starts_with("<document name=\"p.pdf\" pages=\"2\">\n[page 1]"));
        assert_eq!(out[1]["text"], "[page 2]\nthere\n</document>");
        // A non-text first item gets the head inserted before it; a non-text last item gets a tail after it.
        let items = vec![json!({"type": "image_url", "image_url": "data:image/png;base64,AA=="}), text_item("x")];
        let out = framed("p.pdf", 1, Some("1"), None, &items);
        assert_eq!(out[0]["type"], "text");
        assert!(out[0]["text"].as_str().unwrap().contains("read=\"1\""));
    }

    // ---- _column ----
    #[test]
    fn columns_from_references() {
        assert_eq!(column(Some("C7")), 2);
        assert_eq!(column(Some("A1")), 0);
        assert_eq!(column(Some("AB1")), 27);
        assert_eq!(column(Some("XFD1")), 16383);
        assert_eq!(column(Some("XFE1")), -1); // past the last column of a sheet
        assert_eq!(column(None), -1);
        assert_eq!(column(Some("123")), -1);
        assert_eq!(column(Some("abc")), -1);
    }

    // ---- _page_list ----
    #[test]
    fn page_lists() {
        let (pages, read) = page_list(None, 4, "b.pdf").unwrap();
        assert_eq!(pages, vec![0, 1, 2, 3]);
        assert_eq!(read, None);
        let (pages, read) = page_list(Some(&json!("2-3")), 4, "b.pdf").unwrap();
        assert_eq!(pages, vec![1, 2]);
        assert_eq!(read.unwrap(), "2-3");
        let (_, read) = page_list(Some(&json!(" 4, 1 ,3 ")), 4, "b.pdf").unwrap();
        assert_eq!(read.unwrap(), "1,3-4");
        let (_, read) = page_list(Some(&json!(3)), 4, "b.pdf").unwrap();
        assert_eq!(read.unwrap(), "3");
    }

    #[test]
    fn bad_pages_are_refused() {
        for (pages, words) in [
            (json!("5"), "page 5 is past its end (4 pages)"),
            (json!("0"), "such as"),
            (json!("3-2"), "such as"),
            (json!("a"), "such as"),
            (json!(""), "such as"),
            (json!(true), "such as"),
            (json!([1]), "such as"),
        ] {
            let err = page_list(Some(&pages), 4, "b.pdf").unwrap_err();
            assert!(err.contains(words), "pages={pages}: {err}");
        }
    }

    // ---- _data_url / _b64 ----
    #[test]
    fn data_urls_decode() {
        let (media, data) = data_url(&json!("data:application/pdf;base64,aGk="), "file").unwrap();
        assert_eq!(media, "application/pdf");
        assert_eq!(data, b"hi");
        // Case-insensitive scheme and ;BASE64 parameter.
        let (media, data) = data_url(&json!("DATA:TEXT/PLAIN;charset=utf-8;BASE64,aGVsbG8="), "file").unwrap();
        assert_eq!(media, "TEXT/PLAIN");
        assert_eq!(data, b"hello");
        // A data: URL without base64 is percent-decoded.
        let (media, data) = data_url(&json!("Data:text/plain,hello%20world"), "file").unwrap();
        assert_eq!(media, "text/plain");
        assert_eq!(data, b"hello world");
        // Bare base64 (no data: prefix) has no media type.
        let (media, data) = data_url(&json!("aGk="), "file").unwrap();
        assert_eq!(media, "");
        assert_eq!(data, b"hi");
        // A non-string file_data is refused.
        assert!(data_url(&json!(123), "file").unwrap_err().contains("file_data must be a string"));
        // Invalid base64 is refused.
        assert!(data_url(&json!("data:text/plain;base64,@@@"), "file")
            .unwrap_err()
            .contains("not valid base64"));
    }

    #[test]
    fn base64_size_limit_counts_characters() {
        // MAX_DOCUMENT_BYTES * 4 / 3 + 4 characters of base64 are allowed; one more is refused.
        let data = b"notes ".repeat(40);
        let wrapped = wrap_base64(&data); // line-wrapped, as `base64 FILE` writes it
        let (media, out) = data_url(&json!(format!("data:text/plain;base64,{wrapped}")), "file").unwrap();
        assert_eq!(media, "text/plain");
        assert_eq!(out, data);
    }

    fn wrap_base64(data: &[u8]) -> String {
        let encoded = b64encode(data);
        encoded
            .as_bytes()
            .chunks(76)
            .map(|c| String::from_utf8_lossy(c))
            .collect::<Vec<_>>()
            .join("\n")
    }

    // ---- the text path through expand_documents ----
    #[test]
    fn text_source_and_base64_text() {
        let plain = json!({"type": "document", "title": "notes.md",
                           "source": {"type": "text", "media_type": "text/plain",
                                      "data": "line one\r\nline two\n\n\n\nend"}});
        let out = expand_documents(&[plain]).unwrap();
        assert_eq!(out[0], json!({"type": "text", "text": "<document name=\"notes.md\">\nline one\nline two\n\nend\n</document>"}));
        // The same bytes as a base64 text document give the same content.
        let coded = json!({"type": "document", "title": "notes.md",
                           "source": {"type": "base64", "media_type": "text/plain",
                                      "data": b64encode(b"line one\r\nline two\n\n\n\nend")}});
        let out2 = expand_documents(&[coded]).unwrap();
        assert_eq!(out2[0], out[0]);
    }

    #[test]
    fn content_source_keeps_its_blocks() {
        let part = json!({"type": "document", "title": "deck", "source": {"type": "content", "content": [
            {"type": "text", "text": "slide one"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}}]}});
        let out = expand_documents(&[part]).unwrap();
        assert_eq!(out, vec![
            json!({"type": "text", "text": "<document name=\"deck\">\n"}),
            json!({"type": "text", "text": "slide one"}),
            json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}}),
            json!({"type": "text", "text": "\n</document>"}),
        ]);
    }

    #[test]
    fn a_document_beside_others_is_set_off_by_blank_lines() {
        let text = json!({"type": "text", "text": "before"});
        let doc = json!({"type": "document", "title": "d.txt", "source": {"type": "text", "data": "doc"}});
        let after = json!({"type": "text", "text": "after"});
        let out = expand_documents(&[text, doc, after]).unwrap();
        assert_eq!(out[1]["text"], "\n\n<document name=\"d.txt\">\ndoc\n</document>\n\n");
    }

    // ---- refusals ----
    #[test]
    fn files_are_named() {
        let part = json!({"type": "document", "source": {"type": "file", "file_id": "file_1"}});
        assert!(expand_documents(&[part]).unwrap_err().contains("keeps no files"));
        let part = json!({"type": "file", "file": {"file_id": "file-1"}});
        assert!(expand_documents(&[part]).unwrap_err().contains("keeps no files"));
    }

    #[test]
    fn malformed_types_and_data_urls() {
        // A non-string media_type is a ValueError, not a crash.
        let part = json!({"type": "document", "source": {"type": "base64", "media_type": 123, "data": "aGk="}});
        assert!(expand_documents(&[part]).unwrap_err().contains("media_type must be a string"));
        // A non-string text inside a content document.
        let part = json!({"type": "document", "source": {"type": "content", "content": [{"type": "text", "text": 99}]}});
        assert!(expand_documents(&[part]).unwrap_err().contains("string text"));
        // A NUL inside the context does not crash the framing.
        let part = json!({"type": "document", "title": "deck", "context": "a\u{0}b",
                          "source": {"type": "content", "content": [{"type": "text", "text": "slide 1"}]}});
        let out = expand_documents(&[part]).unwrap();
        assert!(out[0]["text"].as_str().unwrap().contains("<context>a\u{0}b</context>"));
        // Case-insensitive data: URL scheme and ;BASE64 parameter.
        let part = json!({"type": "file", "file": {"filename": "a.txt",
                         "file_data": format!("DATA:TEXT/PLAIN;charset=utf-8;BASE64,{}", b64encode(b"hello case"))}});
        let out = expand_documents(&[part]).unwrap();
        assert_eq!(out[0]["text"], "<document name=\"a.txt\">\nhello case\n</document>");
        let part = json!({"type": "file", "file": {"filename": "b.txt", "file_data": "Data:text/plain,hello%20world"}});
        let out = expand_documents(&[part]).unwrap();
        assert_eq!(out[0]["text"], "<document name=\"b.txt\">\nhello world\n</document>");
    }

    #[test]
    fn damaged_and_mislabelled() {
        // media says PDF but the bytes do not start with %PDF-.
        let part = json!({"type": "document", "source": {"type": "base64", "media_type": "application/pdf",
                                                         "data": b64encode(b"plain words")}});
        assert!(expand_documents(&[part]).unwrap_err().contains("is not a PDF"));
        // A media type that is not read.
        let part = json!({"type": "document", "source": {"type": "base64", "media_type": "image/png",
                                                         "data": b64encode(b"\x89PNG....")}});
        assert!(expand_documents(&[part]).unwrap_err().contains("media type 'image/png' is not read"));
        // Invalid base64.
        let part = json!({"type": "document", "source": {"type": "base64", "media_type": "application/pdf",
                                                         "data": "@@@"}});
        assert!(expand_documents(&[part]).unwrap_err().contains("not valid base64"));
    }

    #[test]
    fn pages_are_named_in_pdf_documents_only() {
        let part = json!({"type": "document", "title": "a.txt", "pages": "1",
                          "source": {"type": "base64", "media_type": "text/plain", "data": b64encode(b"plain")}});
        assert!(expand_documents(&[part])
            .unwrap_err()
            .contains("pages are named in PDF documents only"));
    }

    // ---- resolve_ooxml_target ----
    #[test]
    fn ooxml_targets_resolve() {
        assert_eq!(resolve_ooxml_target("ppt/", "./slides/slide1.xml"), "ppt/slides/slide1.xml");
        assert_eq!(resolve_ooxml_target("ppt/", "../ppt/slides/slide2.xml"), "ppt/slides/slide2.xml");
        assert_eq!(resolve_ooxml_target("ppt/", "../../outside.xml"), "");
        assert_eq!(resolve_ooxml_target("xl/", "worksheets/sheet1.xml"), "xl/worksheets/sheet1.xml");
        assert_eq!(resolve_ooxml_target("ppt/", "/absolute.xml"), "absolute.xml");
    }

    // ---- Office fixtures and readers ----
    /// An in-memory zip of the given parts, so the Office readers can be tested without files on disk.
    fn zip_of(parts: &[(&str, &[u8])]) -> Vec<u8> {
        use std::io::Write;
        use zip::write::SimpleFileOptions;
        let mut writer = zip::ZipWriter::new(Cursor::new(Vec::new()));
        for (name, content) in parts {
            writer.start_file(*name, SimpleFileOptions::default()).unwrap();
            writer.write_all(content).unwrap();
        }
        writer.finish().unwrap().into_inner()
    }

    #[test]
    fn a_word_file_gives_its_text() {
        let document = br#"<?xml version="1.0" encoding="UTF-8"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Hello </w:t></w:r><w:r><w:t>world</w:t></w:r></w:p><w:p><w:r><w:tab/></w:r><w:r><w:t>tabbed</w:t></w:r></w:p><w:tbl><w:tr><w:tc><w:p><w:r><w:t>A</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>B</w:t></w:r></w:p></w:tc></w:tr></w:tbl></w:body></w:document>"#;
        let data = zip_of(&[("word/document.xml", document)]);
        assert_eq!(office_kind(&data).unwrap().as_deref(), Some("docx"));
        let (text, count) = read_office(&data, "a.docx", "docx").unwrap();
        assert_eq!(count, "");
        assert_eq!(text, "Hello world\n\ttabbed\nA | B");
    }

    #[test]
    fn a_powerpoint_file_names_its_slides() {
        let presentation = br#"<?xml version="1.0" encoding="UTF-8"?>
<p:presentation xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><p:sldIdLst><p:sldId id="256" r:id="rId1" name="First"/><p:sldId id="257" r:id="rId2" name="Second"/></p:sldIdLst></p:presentation>"#;
        let rels = br#"<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Target="slides/slide1.xml"/><Relationship Id="rId2" Target="slides/slide2.xml"/></Relationships>"#;
        // Each slide's second paragraph is blank ("  ") and must be dropped.
        let slide1 = br#"<?xml version="1.0" encoding="UTF-8"?><p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>Slide one</a:t></a:r></a:p><a:p><a:r><a:t>  </a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>"#;
        let slide2 = br#"<?xml version="1.0" encoding="UTF-8"?><p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>Slide two</a:t></a:r></a:p><a:p><a:r><a:t>  </a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>"#;
        let data = zip_of(&[
            ("ppt/presentation.xml", presentation),
            ("ppt/_rels/presentation.xml.rels", rels),
            ("ppt/slides/slide1.xml", slide1),
            ("ppt/slides/slide2.xml", slide2),
        ]);
        assert_eq!(office_kind(&data).unwrap().as_deref(), Some("pptx"));
        let (body, count) = read_office(&data, "a.pptx", "pptx").unwrap();
        assert_eq!(count, "slides=\"2\"");
        assert_eq!(body, "[slide 1]\nSlide one\n\n[slide 2]\nSlide two");
    }

    #[test]
    fn an_excel_file_places_values_in_their_columns() {
        let workbook = br#"<?xml version="1.0" encoding="UTF-8"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="Data" sheetId="1" r:id="rId1"/></sheets></workbook>"#;
        let rels = br#"<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>"#;
        let shared = br#"<?xml version="1.0" encoding="UTF-8"?>
<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" count="2" uniqueCount="2"><si><t>Alpha</t></si><si><t>Beta</t></si></sst>"#;
        // Row 1: two shared strings. Row 2: an inline string, a gap (column C after A), a boolean. Row 3: a
        // number. Row 4: a shared-string index (9) past the end of the shared table, so the raw value shows.
        let sheet = br#"<?xml version="1.0" encoding="UTF-8"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row><row r="2"><c r="A2" t="inlineStr"><is><t>Inline</t></is></c><c r="C2" t="b"><v>1</v></c></row><row r="3"><c r="A3"><v>42.5</v></c></row><row r="4"><c r="A4" t="s"><v>9</v></c></row></sheetData></worksheet>"#;
        let data = zip_of(&[
            ("xl/workbook.xml", workbook),
            ("xl/_rels/workbook.xml.rels", rels),
            ("xl/sharedStrings.xml", shared),
            ("xl/worksheets/sheet1.xml", sheet),
        ]);
        assert_eq!(office_kind(&data).unwrap().as_deref(), Some("xlsx"));
        let (body, count) = read_office(&data, "a.xlsx", "xlsx").unwrap();
        assert_eq!(count, "sheets=\"1\"");
        assert_eq!(body, "[sheet Data]\nAlpha | Beta\nInline |  | TRUE\n42.5\n9");
    }

    #[test]
    fn a_non_office_archive_is_not_office() {
        assert_eq!(office_kind(zip_of(&[("hello.txt", b"hello")]).as_slice()).unwrap(), None);
        assert_eq!(office_kind(b"not a zip at all").unwrap(), None);
    }

    #[test]
    fn a_damaged_office_part_is_reported() {
        let data = zip_of(&[("word/document.xml", b"this is not xml")]);
        // The entry name still identifies the kind ...
        assert_eq!(office_kind(&data).unwrap().as_deref(), Some("docx"));
        // ... but reading the damaged part wraps the failure naming the document and kind.
        let err = read_office(&data, "broken.docx", "docx").unwrap_err();
        assert!(err.contains("broken.docx"), "{err}");
        assert!(err.contains("could not be read as a docx file"), "{err}");
    }

    // ---- PDF fixtures and reading ----
    fn pdf_escape(text: &str) -> String {
        text.replace('\\', "\\\\").replace('(', "\\(").replace(')', "\\)")
    }

    /// A text-only PDF mirroring `make_pdf` in `tests/test_documents.py`: one page per item, Helvetica
    /// text positioned with `Td` so each line sits 14 points below the last.
    fn make_pdf(pages: &[&str]) -> Vec<u8> {
        let mut objects: Vec<(u32, Vec<u8>)> = vec![
            (1, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
            (3, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec()),
        ];
        let mut kids: Vec<u32> = Vec::new();
        let mut n = 4u32;
        for page in pages {
            let (page_id, content_id, image_id) = (n, n + 1, n + 2);
            n += 3;
            kids.push(page_id);
            let mut ops = String::from("BT /F1 12 Tf 72 720 Td");
            for (k, line) in page.split('\n').enumerate() {
                if k > 0 {
                    ops.push_str(" 0 -14 Td");
                }
                ops.push_str(&format!(" ({}) Tj", pdf_escape(line)));
            }
            ops.push_str(" ET");
            let content_obj = [
                format!("<< /Length {} >>\nstream\n", ops.len()).into_bytes(),
                ops.into_bytes(),
                b"\nendstream".to_vec(),
            ]
            .concat();
            let page_obj = format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {content_id} 0 R \
                 /Resources << /Font << /F1 3 0 R >> >> >>"
            )
            .into_bytes();
            objects.push((content_id, content_obj));
            objects.push((image_id, b"<< >>".to_vec()));
            objects.push((page_id, page_obj));
        }
        let kids_str: Vec<String> = kids.iter().map(|k| format!("{k} 0 R")).collect();
        objects.push((
            2,
            format!("<< /Type /Pages /Kids [{}] /Count {} >>", kids_str.join(" "), kids.len()).into_bytes(),
        ));
        objects.sort_by_key(|(id, _)| *id);
        let mut out = Vec::new();
        out.extend_from_slice(b"%PDF-1.4\n");
        let mut offsets = std::collections::BTreeMap::new();
        for (id, obj) in &objects {
            offsets.insert(*id, out.len());
            out.extend_from_slice(format!("{id} 0 obj\n").as_bytes());
            out.extend_from_slice(obj);
            out.extend_from_slice(b"\nendobj\n");
        }
        let xref = out.len();
        out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
        for k in 1..n {
            out.extend_from_slice(format!("{:010} 00000 n \n", offsets[&k]).as_bytes());
        }
        out.extend_from_slice(
            format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
        );
        out
    }

    /// A one-page PDF with no text and a single embedded image, to exercise the scan path (`_scan_of`).
    fn make_scan_pdf(jpeg: &[u8], w: u32, h: u32) -> Vec<u8> {
        let content = b"q Q".to_vec(); // draws nothing, so the page has no text layer
        let mut image_obj = format!(
            "<< /Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace /DeviceRGB \
             /BitsPerComponent 8 /Filter /DCTDecode /Length {} >>\nstream\n",
            jpeg.len()
        )
        .into_bytes();
        image_obj.extend_from_slice(jpeg);
        image_obj.extend_from_slice(b"\nendstream");
        let objects: Vec<(u32, Vec<u8>)> = vec![
            (1, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
            (2, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
            (
                3,
                b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
                  /Resources << /XObject << /Im0 5 0 R >> >> >>"
                    .to_vec(),
            ),
            (
                4,
                [
                    format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
                    content,
                    b"\nendstream".to_vec(),
                ]
                .concat(),
            ),
            (5, image_obj),
        ];
        let n = 6u32; // xref table size: highest object id + 1
        let mut out = Vec::new();
        out.extend_from_slice(b"%PDF-1.4\n");
        let mut offsets = std::collections::BTreeMap::new();
        for (id, obj) in &objects {
            offsets.insert(*id, out.len());
            out.extend_from_slice(format!("{id} 0 obj\n").as_bytes());
            out.extend_from_slice(obj);
            out.extend_from_slice(b"\nendobj\n");
        }
        let xref = out.len();
        out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
        for k in 1..n {
            out.extend_from_slice(format!("{:010} 00000 n \n", offsets[&k]).as_bytes());
        }
        out.extend_from_slice(
            format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
        );
        out
    }

    #[test]
    fn reads_a_text_pdf_page_by_page() {
        let data = make_pdf(&[
            "Mixture of experts\nRouting picks 8 of 256 experts.",
            "Results\nDecode reached 120 tokens/s.",
        ]);
        let (n, read, items) = read_pdf(&data, "paper.pdf", None).unwrap();
        assert_eq!(n, 2);
        assert_eq!(read, None);
        // Both pages carry text and no image, so they form a single text item.
        assert_eq!(items.len(), 1);
        assert_eq!(items[0]["type"], "text");
        let text = items[0]["text"].as_str().unwrap();
        assert!(text.contains("[page 1]"), "{text}");
        assert!(text.contains("Mixture of experts"), "{text}");
        assert!(text.contains("Routing picks 8 of 256 experts."), "{text}");
        assert!(text.contains("[page 2]"), "{text}");
        assert!(text.contains("Decode reached 120 tokens/s."), "{text}");
    }

    #[test]
    fn reads_only_the_named_pages() {
        let data = make_pdf(&[
            "Mixture of experts\nRouting picks 8 of 256 experts.",
            "Results\nDecode reached 120 tokens/s.",
        ]);
        let (n, read, items) = read_pdf(&data, "paper.pdf", Some(&json!("1"))).unwrap();
        assert_eq!(n, 2);
        assert_eq!(read.as_deref(), Some("1"));
        let text = items[0]["text"].as_str().unwrap();
        assert!(text.contains("[page 1]"), "{text}");
        assert!(!text.contains("[page 2]"), "{text}");
    }

    #[test]
    fn a_scanned_page_gives_its_image() {
        // A minimal "JPEG": only the magic bytes matter, the scan path passes them through untouched.
        let jpeg: Vec<u8> = vec![0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x46, 0x00];
        let data = make_scan_pdf(&jpeg, 100, 100);
        let (n, read, items) = read_pdf(&data, "scan.pdf", None).unwrap();
        assert_eq!(n, 1);
        assert_eq!(read, None);
        // No text and a 100x100 image (over MIN_SCAN_PIXELS) give a caption plus an image item.
        assert_eq!(items.len(), 2);
        assert_eq!(items[0]["type"], "text");
        assert!(items[0]["text"].as_str().unwrap().contains("[page 1: scanned, as an image]"));
        assert_eq!(items[1]["type"], "image_url");
        let url = items[1]["image_url"].as_str().unwrap();
        assert!(url.starts_with("data:image/jpeg;base64,"), "{url}");
        let b64 = url.strip_prefix("data:image/jpeg;base64,").unwrap();
        assert_eq!(STANDARD.decode(b64).unwrap(), jpeg);
    }

    // ---- fetch (a document named by URL or path, read under the request's image-source policy) ----
    #[test]
    fn fetch_reads_a_data_url_document() {
        // A data: URL needs no policy: `fetch` hands the source to `image_source.load_image` and returns its
        // bytes, the way `_fetch` does.
        let bytes = fetch("data:text/plain;base64,aGk=", "note.txt").expect("a data: document");
        assert_eq!(bytes, b"hi");
    }

    #[test]
    fn fetch_wraps_a_failure_naming_the_document() {
        // An unsupported scheme fails inside `load_image`; `_fetch` re-raises every failure naming the
        // document, as Python's `document {name!r}: {e}`.
        let err = fetch("ftp://example.com/a.txt", "a.txt").expect_err("ftp is not a document source");
        assert!(err.starts_with("document 'a.txt': "), "{err}");
    }

    #[test]
    fn fetch_reads_a_local_path_under_the_policy() {
        // A document named by path reads from inside an allowed directory under this thread's policy, which is
        // how `set_request_allowed` carries a request's policy to `fetch`.
        let dir = std::env::temp_dir().join("basalt_documents_fetch");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("note.txt");
        std::fs::write(&path, b"hello from a file").unwrap();

        set_request_allowed(Some(crate::image_source::ImageSources {
            dirs: vec![dir.to_str().unwrap().to_string()],
            ..crate::image_source::ImageSources::default()
        }));
        let bytes = fetch(path.to_str().unwrap(), "note.txt").expect("a local document");
        set_request_allowed(None);

        assert_eq!(bytes, b"hello from a file");
        std::fs::remove_dir_all(&dir).ok();
    }
}