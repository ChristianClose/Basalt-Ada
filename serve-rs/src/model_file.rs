//! Reader for the `.basalt` model-file container (the `BASALTMF` layout of
//! `include/basalt/core/model_format.hpp`, mirrored by `tools/model_file.py`).
//!
//! A pack is one file (version 2) or several parts `NAME-01.basalt`, `NAME-02.basalt`, ...
//! (version 3). Every file opens with a 64 KiB header block: a 64-byte header, then a
//! table of 128-byte section entries (name, offset, byte size, SHA-256, part index),
//! then — in part 1 only — a 40-byte record per later part. Sections themselves live at
//! 2 MiB-aligned offsets after the header block.
//!
//! Only what the server needs is implemented: locate a section and read its bytes. The
//! engine keeps the big tensor sections for itself; the server reads the small
//! `tokenizer/*` and `meta` sections out of the same file the engine is mmap-ing.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// Magic every `.basalt` file starts with.
const MAGIC: &[u8; 8] = b"BASALTMF";
/// The whole header block at the front of every file, in bytes.
const HEADER_BYTES: usize = 64 << 10;
/// Size of the fixed header record.
const HEADER_SIZE: usize = 64;
/// Size of one section-table entry.
const ENTRY_SIZE: usize = 128;
/// Size of one "later part" record (part 1 only).
#[allow(dead_code)] // staged: the pack reader parses the later-part records at this size.
const PART_SIZE: usize = 40;
/// Offset of the name field inside a section entry.
const ENTRY_NAME_OFF: usize = 0;
/// Length of the name field inside a section entry.
const ENTRY_NAME_LEN: usize = 64;
/// Offset of the section's byte offset inside an entry.
const ENTRY_OFFSET_OFF: usize = ENTRY_NAME_OFF + ENTRY_NAME_LEN;
/// Offset of the section's byte size inside an entry.
const ENTRY_SIZE_OFF: usize = ENTRY_OFFSET_OFF + 8;
/// Offset of the section's SHA-256 inside an entry.
const ENTRY_SHA_OFF: usize = ENTRY_SIZE_OFF + 8;
/// Offset of the section's part index inside an entry.
const ENTRY_PART_OFF: usize = ENTRY_SHA_OFF + 32;
/// Version a single-file pack is written as.
const VERSION_SINGLE: u32 = 2;
/// Version a pack-in-parts is written as.
const VERSION_PARTS: u32 = 3;
/// Trailing name of the first part of a multi-file pack.
const FIRST_PART_SUFFIX: &str = "-01.basalt";

/// The pack section holding the model's GGUF metadata (`meta.gguf_kv`): the architecture and chat protocol
/// the dialect selection reads.
const META_SECTION: &str = "meta";

/// One section of the pack: where its bytes live and their hash.
#[derive(Clone, Debug)]
struct SectionEntry {
    offset: u64,
    size: u64,
    part: u8,
    #[allow(dead_code)] // staged: the section reader verifies a section's bytes against this hash.
    sha256: [u8; 32],
}

/// A parsed `.basalt` pack: the section table plus the files the sections live in.
#[derive(Debug)]
pub struct ModelFile {
    sections: HashMap<String, SectionEntry>,
    /// The part files, indexed by part number (part 0 is the file that was opened).
    parts: Vec<PathBuf>,
    #[allow(dead_code)] // staged: the pack loader reports the file's version to the console.
    version: u32,
}

fn read_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(buf[off..off + 4].try_into().expect("u32 in bounds"))
}

fn read_u64(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(buf[off..off + 8].try_into().expect("u64 in bounds"))
}

impl ModelFile {
    /// Opens the pack whose first part is `path`, reading its header and section table.
    pub fn open(path: &Path) -> Result<Self, String> {
        let mut head = [0u8; HEADER_BYTES];
        let mut file = File::open(path)
            .map_err(|e| format!("{}: {}", path.display(), e))?;
        file.read_exact(&mut head)
            .map_err(|e| format!("{}: short header: {}", path.display(), e))?;

        if &head[0..8] != MAGIC {
            return Err(format!("{}: not a .basalt model file", path.display()));
        }
        let version = read_u32(&head, 8);
        let n_sections = read_u32(&head, 12) as usize;
        let file_bytes = read_u64(&head, 16);
        let part = head[24];
        let extra_parts = head[25] as usize;
        if version != VERSION_SINGLE && version != VERSION_PARTS {
            return Err(format!(
                "{}: .basalt version {}, this build reads {} and {}",
                path.display(),
                version,
                VERSION_SINGLE,
                VERSION_PARTS
            ));
        }
        if part != 0 {
            return Err(format!("{}: not part 1", path.display()));
        }
        let file_size = file.metadata().map_err(|e| format!("{}: {}", path.display(), e))?.len();
        if file_size < file_bytes {
            return Err(format!(
                "{}: truncated ({} of {} bytes)",
                path.display(),
                file_size,
                file_bytes
            ));
        }

        let mut sections = HashMap::with_capacity(n_sections);
        for i in 0..n_sections {
            let base = HEADER_SIZE + i * ENTRY_SIZE;
            let name = String::from_utf8_lossy(&head[base + ENTRY_NAME_OFF..base + ENTRY_NAME_OFF + ENTRY_NAME_LEN])
                .trim_end_matches('\0')
                .to_string();
            let offset = read_u64(&head, base + ENTRY_OFFSET_OFF);
            let size = read_u64(&head, base + ENTRY_SIZE_OFF);
            let mut sha = [0u8; 32];
            sha.copy_from_slice(&head[base + ENTRY_SHA_OFF..base + ENTRY_SHA_OFF + 32]);
            let part_index = head[base + ENTRY_PART_OFF];
            if (part_index as usize) > extra_parts {
                return Err(format!("{}: section {} names a missing part", path.display(), name));
            }
            sections.insert(
                name,
                SectionEntry { offset, size, part: part_index, sha256: sha },
            );
        }

        // Part 1 records the sizes of the later parts; resolve their file names.
        let mut parts = vec![path.to_path_buf()];
        for i in 1..=extra_parts {
            let where_ = part_path(path, i)?;
            if !where_.exists() {
                return Err(format!("{}: missing", where_.display()));
            }
            parts.push(where_);
        }

        Ok(ModelFile { sections, parts, version })
    }

    /// True when the pack carries a section under `name`.
    pub fn has(&self, name: &str) -> bool {
        self.sections.contains_key(name)
    }

    /// The `(offset, size)` of a section, if present.
    #[cfg(test)] // only the synthetic-pack test reads a section's offset and size; production reads sections through read().
    pub fn section(&self, name: &str) -> Option<(u64, u64)> {
        self.sections.get(name).map(|e| (e.offset, e.size))
    }

    /// Every section name in the pack.
    #[allow(dead_code)] // staged: the model-pack tooling lists the pack's sections through this.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.sections.keys().map(String::as_str)
    }

    /// Reads a whole section into memory.
    pub fn read(&self, name: &str) -> Result<Vec<u8>, String> {
        let entry = self
            .sections
            .get(name)
            .ok_or_else(|| format!("no section named {}", name))?;
        let path = &self.parts[entry.part as usize];
        let mut file = File::open(path).map_err(|e| format!("{}: {}", path.display(), e))?;
        file.seek(SeekFrom::Start(entry.offset))
            .map_err(|e| format!("{}: seek: {}", path.display(), e))?;
        let mut buf = vec![0u8; entry.size as usize];
        file.read_exact(&mut buf)
            .map_err(|e| format!("{}: short read of {}: {}", path.display(), name, e))?;
        Ok(buf)
    }

    /// Reads a section and parses it as UTF-8 JSON text.
    pub fn read_str(&self, name: &str) -> Result<String, String> {
        let bytes = self.read(name)?;
        String::from_utf8(bytes).map_err(|e| format!("section {}: not UTF-8: {}", name, e))
    }

    /// The model's chat facts from the pack's `meta` — the two keys Python's `modelfile.py` lifts out of
    /// `meta.gguf_kv` to pick and refine a dialect: its architecture (`gguf_kv["general.architecture"]`)
    /// and its chat protocol (Python's `chat_protocol`). A pack whose `meta` carries no `gguf_kv`, or no
    /// architecture, reads as `None`s, exactly as Python's `.get` chain does.
    pub fn chat_facts(&self) -> Result<ChatFacts, String> {
        let meta_text = self.read_str(META_SECTION)?;
        let meta: serde_json::Value = serde_json::from_str(&meta_text)
            .map_err(|e| format!("{} is not JSON: {}", META_SECTION, e))?;
        let kv = meta
            .get("gguf_kv")
            .and_then(serde_json::Value::as_object)
            .cloned()
            .unwrap_or_default();
        let arch = kv
            .get("general.architecture")
            .and_then(serde_json::Value::as_str)
            .map(str::to_string);
        let chat_protocol = crate::dialect::chat_protocol(&kv);
        Ok(ChatFacts {
            arch,
            chat_protocol,
        })
    }
}

/// The model's identity facts the dialect selection reads off a pack.
pub struct ChatFacts {
    /// `gguf_kv["general.architecture"]`: the architecture, the dialect selector. `None` when the pack
    /// carries no such key (Python's `cfg.get("arch")` reads `None`).
    pub arch: Option<String>,
    /// The protocol the pack's chat is written in (Python's `chat_protocol`). `None` when unreadable.
    pub chat_protocol: Option<String>,
}

/// The file of part `index` (from 0) of the pack whose first part is `first`.
fn part_path(first: &Path, index: usize) -> Result<PathBuf, String> {
    let name = first
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| format!("{}: not UTF-8", first.display()))?;
    if !name.ends_with(FIRST_PART_SUFFIX) {
        return Err(format!("{}: not named -01", name));
    }
    let stem = &name[..name.len() - FIRST_PART_SUFFIX.len()];
    Ok(first.with_file_name(format!("{}-{:02}.basalt", stem, index + 1)))
}

#[cfg(test)]
#[path = "../test/test_model_file.rs"]
pub(crate) mod tests;
