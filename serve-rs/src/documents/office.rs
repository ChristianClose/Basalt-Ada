#[allow(unused_imports)]
use super::*;

// ------------------------------------------------------------------------------------------------ Office files
/// Why an Office file could not be read. `Refused` is a size or count limit, which `_read_office` re-raises
/// unchanged; `Damaged` is a bad archive or XML part, which it wraps naming the document and kind.
pub(super) enum OfficeError {
    Refused(String),
    Damaged(String),
}

/// The zip archive of `data`, refused before its central directory is read when it lists too many entries: every
/// record starts with its signature, so the signatures are an upper bound on the entries.
pub(super) fn open_archive(data: &[u8]) -> Result<zip::ZipArchive<Cursor<&[u8]>>, OfficeError> {
    if data.windows(4).filter(|w| w == b"PK\x01\x02").count() > MAX_OFFICE_ENTRIES {
        return Err(OfficeError::Refused(format!(
            "an Office archive has too many entries (more than {MAX_OFFICE_ENTRIES})"
        )));
    }
    zip::ZipArchive::new(Cursor::new(data))
        .map_err(|e| OfficeError::Damaged(format!("the Office archive could not be opened: {e}")))
}

/// What kind of Office file `data` is ("docx"/"pptx"/"xlsx"), or None.
pub(super) fn office_kind(data: &[u8]) -> Result<Option<String>, String> {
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
pub(super) fn read_office(data: &[u8], name: &str, kind: &str) -> Result<(String, String), String> {
    match read_office_inner(data, kind) {
        Ok(pair) => Ok(pair),
        Err(OfficeError::Refused(message)) => Err(message),
        Err(OfficeError::Damaged(message)) => Err(format!(
            "document {} could not be read as a {kind} file: {message}",
            repr_str(name)
        )),
    }
}

pub(super) fn read_office_inner(data: &[u8], kind: &str) -> Result<(String, String), OfficeError> {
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
pub(super) fn xml_part(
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

pub(super) fn parse_xml(bytes: &[u8]) -> Result<roxmltree::Document<'_>, OfficeError> {
    let text = std::str::from_utf8(bytes)
        .map_err(|e| OfficeError::Damaged(format!("an Office part is not UTF-8: {e}")))?;
    roxmltree::Document::parse(text)
        .map_err(|e| OfficeError::Damaged(format!("an Office XML part could not be parsed: {e}")))
}

/// Whether `node` is the element `{ns}local` — ElementTree's `node.tag == "{ns}local"`.
pub(super) fn is_tag(node: roxmltree::Node, ns: &str, local: &str) -> bool {
    if !node.is_element() {
        return false;
    }
    let name = node.tag_name();
    name.namespace() == Some(ns) && name.name() == local
}

/// The concatenated text of every `{ns}local` descendant — ElementTree's `"".join(t.text for t in node.iter(tag))`.
pub(super) fn text_of_node(node: roxmltree::Node, ns: &str, local: &str) -> String {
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
pub(super) fn paragraphs(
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
pub(super) fn shared_strings(bytes: &[u8]) -> Result<Vec<String>, OfficeError> {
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
pub(super) fn docx_text(bytes: &[u8]) -> Result<String, OfficeError> {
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
pub(super) fn sheet_text(bytes: &[u8], shared: &[String], room: &mut i64) -> Result<String, OfficeError> {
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
pub(super) fn targets(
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

