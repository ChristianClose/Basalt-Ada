//! The file that hands a request's encoded pictures and videos to the engine, and the memory of those it has read.
//!
//! Port of `serve/engine/media_file.py`. A request's media file holds one head per picture or video — its identity,
//! its parts and rows — followed by the media's bytes when the server still carries them; a media the engine has read
//! before is named by its head alone, with the rows field standing in for its bytes. `ReadMedia` is the bounded LRU of
//! media the engine has read, and `RawKeys` the bounded map of raw image digests to normalized cache keys. The
//! engine-coupled half of `MediaFile` — `supply`'s gather, pin and lock dance against the live vision engine — lands
//! with p3-vision-engine; the pure file layout, the parsers and the bounded maps are ported here and tested.
#![allow(dead_code)] // TODO(p3-vision): remove once the engine (p3-vision-engine) wires every entry point.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// The magic ahead of a picture or video in a request's file: "SVI1".
pub const MEDIA_MAGIC: i32 = 0x3149_5653;
/// The engine's refusal of a request that names media it does not hold, followed by their places.
pub const MEDIA_NEEDED: &str = "media rows needed ";
/// Pictures and videos the engine has read, remembered by key.
pub const MEDIA_READ_MAX: usize = 4096;
/// Raw image digests kept before the oldest is dropped.
pub const RAW_KEYS_MAX: usize = 256;
/// The size of a media head: `<4iQ` — magic, parts, rows, 0, identity.
pub const MEDIA_HEAD_SIZE: usize = 24;

/// An encoded video: `groups` records of `rows` rows each, and each group's time in seconds.
#[derive(Clone, Debug, PartialEq)]
pub struct VideoRows {
    pub groups: i64,
    pub rows: i64,
    pub times: Vec<f64>,
}

/// `video_rows(line)`: a video reply's `OK <groups> <nx> <ny> <ms> <time,...>` as VideoRows. The engine only ever
/// sends well-formed replies, so a short or malformed line yields zero fields rather than raising.
pub fn video_rows(line: &str) -> VideoRows {
    let w: Vec<&str> = line.split_whitespace().collect();
    let groups = w.get(1).and_then(|s| s.parse().ok()).unwrap_or(0);
    let nx = w.get(2).and_then(|s| s.parse().ok()).unwrap_or(0);
    let ny = w.get(3).and_then(|s| s.parse().ok()).unwrap_or(0);
    let times = w
        .get(5)
        .map_or_else(Vec::new, |s| s.split(',').filter_map(|t| t.parse().ok()).collect());
    VideoRows {
        groups,
        rows: nx * ny,
        times,
    }
}

/// A media's rows: an image's token count, or a video's VideoRows.
#[derive(Clone, Debug, PartialEq)]
pub enum Rows {
    Image(i64),
    Video(VideoRows),
}

/// A picture or video of a request: its key in the server's cache, its name for the engine (the digest of its rows as
/// they were first encoded), its rows and their verified bytes — None when its name stands for them. The `fit` canvas
/// survives when only the name remains, so a cache hit still reports the size the encoder used.
#[derive(Clone, Debug)]
pub struct Media {
    pub key: String,
    pub name: String,
    pub rows: Rows,
    pub blob: Option<Vec<u8>>,
    pub fit: Option<(i64, i64)>,
}

impl Media {
    /// The same media with its bytes dropped — the name stands for them from now on.
    pub fn without_blob(&self) -> Media {
        Media {
            blob: None,
            ..self.clone()
        }
    }
}

/// The raw image digests of a request, mapped to their normalized cache keys, in insertion order: an update keeps its
/// place, so trimming drops the oldest-inserted. The caller holds the vision lock.
#[derive(Default)]
pub struct RawKeys(Vec<(String, String)>);

impl RawKeys {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn get(&self, key: &str) -> Option<&str> {
        self.0.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
    }

    pub fn set(&mut self, key: String, value: String) {
        match self.0.iter_mut().find(|(k, _)| *k == key) {
            Some(slot) => slot.1 = value,
            None => self.0.push((key, value)),
        }
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Keep the latest RAW_KEYS_MAX, dropping the oldest-inserted.
    pub fn trim(&mut self) {
        let overflow = self.0.len().saturating_sub(RAW_KEYS_MAX);
        self.0.drain(..overflow);
    }
}

/// `trim_raw_keys`: keep the latest RAW_KEYS_MAX raw image keys. Caller holds the vision lock.
pub fn trim_raw_keys(raw_keys: &mut RawKeys) {
    raw_keys.trim();
}

/// The pictures and videos the engine has read, by key; the latest MEDIA_READ_MAX of them, least-recently-first.
/// Under a lock of its own: a request notes its media while another one's encode, waiting for the engine, holds the
/// vision lock.
pub struct ReadMedia {
    max: usize,
    lock: Mutex<Vec<(String, Media)>>,
}

impl ReadMedia {
    pub fn new() -> Self {
        Self::with_max(MEDIA_READ_MAX)
    }

    /// A ReadMedia bounded to `max` — the Python tests patch `MEDIA_READ_MAX`, so the bound is a parameter here.
    pub fn with_max(max: usize) -> Self {
        ReadMedia {
            max,
            lock: Mutex::new(Vec::new()),
        }
    }

    fn guard(&self) -> std::sync::MutexGuard<'_, Vec<(String, Media)>> {
        self.lock.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Note each media as read: update its entry and mark it most-recent, then drop the oldest past the bound.
    pub fn note(&self, media: &[Media]) {
        let mut map = self.guard();
        for m in media {
            map.retain(|(k, _)| k != &m.key);
            map.push((m.key.clone(), m.clone()));
        }
        while map.len() > self.max {
            map.remove(0);
        }
    }

    /// The media read under `key`, if any. A plain lookup: it does not reorder the bound.
    pub fn get(&self, key: &str) -> Option<Media> {
        self.guard().iter().find(|(k, _)| k == key).map(|(_, m)| m.clone())
    }

    pub fn clear(&self) {
        self.guard().clear();
    }

    /// The keys still remembered, least-recently-first.
    pub fn keys(&self) -> Vec<String> {
        self.guard().iter().map(|(k, _)| k.clone()).collect()
    }
}

/// Pack one media head: the magic, its parts, the rows field (its rows when the media is named by its head alone,
/// else 0 because its bytes follow), a zero, and the identity read from the first 16 hex characters of its name.
pub fn pack_media_head(parts: i32, rows: i32, name: &str) -> [u8; MEDIA_HEAD_SIZE] {
    let hex: String = name.chars().take(16).collect();
    let identity = u64::from_str_radix(&hex, 16).unwrap_or(0);
    let mut out = [0u8; MEDIA_HEAD_SIZE];
    out[0..4].copy_from_slice(&MEDIA_MAGIC.to_le_bytes());
    out[4..8].copy_from_slice(&parts.to_le_bytes());
    out[8..12].copy_from_slice(&rows.to_le_bytes());
    out[12..16].copy_from_slice(&0i32.to_le_bytes());
    out[16..24].copy_from_slice(&identity.to_le_bytes());
    out
}

/// Unpack one media head: (magic, parts, rows, zero, identity). None when the bytes are too short.
pub fn unpack_media_head(bytes: &[u8]) -> Option<(i32, i32, i32, i32, u64)> {
    if bytes.len() < MEDIA_HEAD_SIZE {
        return None;
    }
    Some((
        i32::from_le_bytes(bytes[0..4].try_into().ok()?),
        i32::from_le_bytes(bytes[4..8].try_into().ok()?),
        i32::from_le_bytes(bytes[8..12].try_into().ok()?),
        i32::from_le_bytes(bytes[12..16].try_into().ok()?),
        u64::from_le_bytes(bytes[16..24].try_into().ok()?),
    ))
}

/// The bytes of a request's media file: each media's head, then its bytes when it carries them. A media the engine has
/// read before is named by its head alone — the rows field stands in for its rows and no bytes follow.
pub fn media_file_bytes(media: &[Media]) -> Vec<u8> {
    let mut out = Vec::new();
    for m in media {
        let (parts, rows) = match &m.rows {
            Rows::Video(v) => (v.groups as i32, v.rows as i32),
            Rows::Image(tokens) => (1, *tokens as i32),
        };
        let rows_field = if m.blob.is_none() { rows } else { 0 };
        out.extend_from_slice(&pack_media_head(parts, rows_field, &m.name));
        if let Some(blob) = &m.blob {
            out.extend_from_slice(blob);
        }
    }
    out
}

/// Engine-owned media handles with a verified-byte fallback for cache eviction or restart. `legacy_path` writes the
/// verified bytes to a plain file the engine can read by path, after invalidating whatever cached the handle.
pub struct MediaManifest {
    pub path: PathBuf,
    pub blobs: Vec<Vec<u8>>,
    pub invalidate: Box<dyn Fn() + Send + Sync>,
}

impl MediaManifest {
    /// Write the verified bytes to `path` and hand back that path, after invalidating the cached handle.
    pub fn legacy_path(&self) -> std::io::Result<&Path> {
        (self.invalidate)();
        let mut data = Vec::new();
        for blob in &self.blobs {
            data.extend_from_slice(blob);
        }
        std::fs::write(&self.path, data)?;
        Ok(&self.path)
    }
}

/// A request's embeddings file: where it lives, the media it names (their bytes dropped, since the file carries them),
/// and the places whose bytes the file holds. An engine that has to read one again refuses the request before its
/// first token, and `supply` puts those rows in the file — its gather/pin/lock half lands with p3-vision-engine.
pub struct MediaFile {
    pub path: PathBuf,
    pub media: Vec<Media>,
    pub with_rows: HashSet<usize>,
}

impl MediaFile {
    /// Write the request's media file into `workdir` and remember what it holds. Each media the engine has read before
    /// is named by its head alone; the rest carry their rows. A failed write leaves no partial file behind.
    pub fn write(media: &[Media], workdir: &Path) -> std::io::Result<MediaFile> {
        let name = format!("req-{}.sve", &uuid::Uuid::new_v4().simple().to_string()[..12]);
        let path = workdir.join(name);
        if let Err(e) = std::fs::write(&path, media_file_bytes(media)) {
            let _ = std::fs::remove_file(&path);
            return Err(e);
        }
        let names: Vec<Media> = media.iter().map(|m| m.without_blob()).collect();
        let with_rows: HashSet<usize> = media
            .iter()
            .enumerate()
            .filter(|(_, m)| m.blob.is_some())
            .map(|(i, _)| i)
            .collect();
        Ok(MediaFile {
            path,
            media: names,
            with_rows,
        })
    }

    /// The engine has read this request's prompt: from now on its media can be named.
    pub fn read(&self, seen: &ReadMedia) {
        seen.note(&self.media);
    }

    /// The places `error` (the engine's refusal) asks for rows of, or None when it is not a media-rows refusal.
    pub fn needed_places(error: &str) -> Option<HashSet<usize>> {
        let rest = error.strip_prefix(MEDIA_NEEDED)?;
        Some(rest.split(',').filter_map(|s| s.parse().ok()).collect())
    }

    /// The places that must be re-supplied: those the engine named, plus the ones this file already carries. None
    /// when the file already holds everything asked for, so the request fails rather than being rewritten for nothing.
    pub fn places_to_supply(&self, error: &str) -> Option<HashSet<usize>> {
        let named = Self::needed_places(error)?;
        let need: HashSet<usize> = named.union(&self.with_rows).copied().collect();
        if need == self.with_rows {
            None
        } else {
            Some(need)
        }
    }
}

#[cfg(test)]
#[path = "../test/test_media_file.rs"]
mod tests;
