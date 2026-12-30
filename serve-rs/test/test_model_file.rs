use super::*;
use std::io::Write;

/// Builds a minimal single-file pack on disk: a header, a section table, and the
/// section bytes at a 2 MiB-aligned offset. Returns the file path.
pub(crate) fn write_pack(dir: &Path, sections: &[(&str, &[u8])]) -> PathBuf {
    let path = dir.join("test.basalt");
    let mut file = File::create(&path).unwrap();

    // Layout: header block (HEADER_BYTES), then each section at a 2 MiB-aligned offset.
    let align = 2u64 << 20;
    let mut offsets = Vec::new();
    let mut pos = HEADER_BYTES as u64;
    for (_, data) in sections {
        pos = (pos + align - 1) / align * align;
        offsets.push(pos);
        pos += data.len() as u64;
    }
    let file_bytes = pos;

    // Header record.
    let mut head = vec![0u8; HEADER_BYTES];
    head[0..8].copy_from_slice(MAGIC);
    head[8..12].copy_from_slice(&VERSION_SINGLE.to_le_bytes());
    head[12..16].copy_from_slice(&(sections.len() as u32).to_le_bytes());
    head[16..24].copy_from_slice(&file_bytes.to_le_bytes());
    head[24] = 0; // part
    head[25] = 0; // extra_parts

    // Section table.
    for (i, (name, data)) in sections.iter().enumerate() {
        let base = HEADER_SIZE + i * ENTRY_SIZE;
        head[base..base + name.len()].copy_from_slice(name.as_bytes());
        head[base + ENTRY_OFFSET_OFF..base + ENTRY_OFFSET_OFF + 8]
            .copy_from_slice(&offsets[i].to_le_bytes());
        head[base + ENTRY_SIZE_OFF..base + ENTRY_SIZE_OFF + 8]
            .copy_from_slice(&(data.len() as u64).to_le_bytes());
        head[base + ENTRY_PART_OFF] = 0;
    }

    file.write_all(&head).unwrap();
    // Pad to the first section offset, then write each section.
    let mut pos = HEADER_BYTES as u64;
    for (_, data) in sections.iter() {
        pos = (pos + align - 1) / align * align;
        file.write_all(&vec![0u8; (pos - file.metadata().unwrap().len()) as usize]).unwrap();
        file.write_all(data).unwrap();
        pos += data.len() as u64;
    }
    file.flush().unwrap();
    path
}

#[test]
fn reads_sections_from_a_synthetic_pack() {
    let dir = std::env::temp_dir().join("basalt_rs_model_file_test");
    std::fs::create_dir_all(&dir).unwrap();
    let vocab = br#"{"<think>": 248068, "hello": 1}"#.to_vec();
    let path = write_pack(&dir, &[("tokenizer/vocab.json", &vocab), ("meta", b"{}")]);

    let mf = ModelFile::open(&path).unwrap();
    assert!(mf.has("tokenizer/vocab.json"));
    assert!(mf.has("meta"));
    assert!(!mf.has("nope"));
    assert_eq!(mf.read("tokenizer/vocab.json").unwrap(), vocab);
    assert_eq!(mf.read_str("meta").unwrap(), "{}");
    let (off, size) = mf.section("tokenizer/vocab.json").unwrap();
    assert_eq!(size, vocab.len() as u64);
    assert!(off >= HEADER_BYTES as u64);

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn rejects_a_non_basalt_file() {
    let dir = std::env::temp_dir().join("basalt_rs_model_file_bad");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("bad.basalt");
    // A full header block, but the wrong magic: the magic check must fire, not the length check.
    let mut head = vec![0u8; HEADER_BYTES];
    head[0..8].copy_from_slice(b"NOTBASAL");
    std::fs::write(&path, head).unwrap();
    let err = ModelFile::open(&path).unwrap_err();
    assert!(err.contains("not a .basalt"), "got: {}", err);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn chat_facts_lift_the_arch_and_protocol_from_the_meta() {
    let dir = std::env::temp_dir().join("basalt_rs_chat_facts_test");
    std::fs::create_dir_all(&dir).unwrap();
    let meta = br#"{"gguf_kv": {"general.architecture": "qwen4exp", "tokenizer.chat_protocol": "qwen4"}}"#
        .to_vec();
    let path = write_pack(&dir, &[("meta", &meta)]);
    let mf = ModelFile::open(&path).unwrap();
    let facts = mf.chat_facts().unwrap();
    assert_eq!(facts.arch.as_deref(), Some("qwen4exp"));
    assert_eq!(facts.chat_protocol.as_deref(), Some("qwen4"));
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_meta_without_gguf_kv_reads_as_no_facts() {
    let dir = std::env::temp_dir().join("basalt_rs_chat_facts_empty_test");
    std::fs::create_dir_all(&dir).unwrap();
    let path = write_pack(&dir, &[("meta", b"{}")]);
    let mf = ModelFile::open(&path).unwrap();
    let facts = mf.chat_facts().unwrap();
    assert_eq!(facts.arch, None);
    assert_eq!(facts.chat_protocol, None);
    std::fs::remove_dir_all(&dir).ok();
}

// A Qwen4-style template: thinking off is written compactly as `<think></think>` — the shape
// is_qwen4_template reads — reduced to what the dialect selection depends on.
const QWEN4_STYLE: &str =
    "{%- if add_generation_prompt -%}{{- '<think></think>' -}}{%- endif -%}";

/// The pack's meta picks the model's dialect (server.py's dialect_for over the pack's facts).
#[test]
fn the_pack_facts_pick_the_dialect() {
    let dir = std::env::temp_dir().join("basalt_rs_dialect_for_pack_test");
    std::fs::create_dir_all(&dir).unwrap();
    let meta =
        br#"{"gguf_kv": {"general.architecture": "qwen4exp", "tokenizer.chat_protocol": "qwen4"}}"#
            .to_vec();
    let path = write_pack(
        &dir,
        &[
            ("meta", &meta),
            ("tokenizer/chat_template.jinja", QWEN4_STYLE.as_bytes()),
        ],
    );
    let mf = ModelFile::open(&path).unwrap();
    let dialect = crate::dialect::dialect_for_pack(&mf).unwrap();
    assert_eq!(dialect.name(), "qwen4");
    std::fs::remove_dir_all(&dir).ok();
}

/// With no protocol, the pack's own template says Qwen4's (server.py's template fallback).
#[test]
fn the_pack_template_picks_qwen4_when_the_protocol_is_absent() {
    let dir = std::env::temp_dir().join("basalt_rs_dialect_for_pack_template_test");
    std::fs::create_dir_all(&dir).unwrap();
    let meta = br#"{"gguf_kv": {"general.architecture": "qwen4exp"}}"#.to_vec();
    let path = write_pack(
        &dir,
        &[
            ("meta", &meta),
            ("tokenizer/chat_template.jinja", QWEN4_STYLE.as_bytes()),
        ],
    );
    let mf = ModelFile::open(&path).unwrap();
    let dialect = crate::dialect::dialect_for_pack(&mf).unwrap();
    assert_eq!(dialect.name(), "qwen4");
    std::fs::remove_dir_all(&dir).ok();
}

/// An architecture with no dialect is refused, naming it.
#[test]
fn an_unknown_architecture_has_no_dialect() {
    let dir = std::env::temp_dir().join("basalt_rs_dialect_for_pack_unknown_test");
    std::fs::create_dir_all(&dir).unwrap();
    let meta = br#"{"gguf_kv": {"general.architecture": "made-up"}}"#.to_vec();
    let path = write_pack(
        &dir,
        &[
            ("meta", &meta),
            ("tokenizer/chat_template.jinja", QWEN4_STYLE.as_bytes()),
        ],
    );
    let mf = ModelFile::open(&path).unwrap();
    let err = crate::dialect::dialect_for_pack(&mf)
        .err()
        .expect("an unknown architecture must be refused");
    assert!(err.contains("made-up"), "got: {}", err);
    std::fs::remove_dir_all(&dir).ok();
}

/// A pack with no chat template falls back to the bundled serve/chat_template.jinja.
#[test]
fn a_pack_without_a_template_falls_back_to_the_bundled_one() {
    let dir = std::env::temp_dir().join("basalt_rs_dialect_for_pack_bundled_test");
    std::fs::create_dir_all(&dir).unwrap();
    let meta =
        br#"{"gguf_kv": {"general.architecture": "qwen4exp", "tokenizer.chat_protocol": "qwen4"}}"#
            .to_vec();
    let path = write_pack(&dir, &[("meta", &meta)]);
    let mf = ModelFile::open(&path).unwrap();
    let dialect = crate::dialect::dialect_for_pack(&mf).unwrap();
    assert_eq!(dialect.name(), "qwen4");
    std::fs::remove_dir_all(&dir).ok();
}
