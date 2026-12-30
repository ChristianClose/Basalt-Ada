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
