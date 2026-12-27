//! Request-local per-image `--debug` output. Only the encoder knows its pixel canvas, so the server reports what the
//! encoder told it — one line per image a request named — and tracks only the images it attempted.
//!
//! Port of `serve/engine/vision_debug.py`. Python scopes the report with a `ContextVar`; the Rust port keeps it in a
//! thread-local, and [`reporting`] is the scope that opens it, runs the body, and prints the per-image lines — so the
//! engine must keep one request's reporting scope and its image reads/encodes on the same thread. Python's `round`
//! (halves to the even neighbour) is reproduced by [`round_half_even`]; `_image_size` reads PNG/JPEG/GIF headers
//! directly instead of going through PIL, swapping a JPEG's width and height when its EXIF orientation is a turn.
#![allow(dead_code)] // TODO(p3-vision): remove once the engine (p3-vision-engine) wires every entry point.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::LazyLock;

use regex::Regex;

/// One image's debug facts: its token count, how long encoding it took in milliseconds, whether it came from the
/// server's cache rather than the encoder, and the pixel canvas the encoder fitted it to (None when only the media's
/// name is known, so its canvas was never recorded).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImageInfo {
    pub tokens: i64,
    pub ms: f64,
    pub hit: bool,
    pub fit: Option<(i64, i64)>,
}

/// What one request has gathered for its debug lines: each image's raw bytes in read order, and each image's parsed
/// info (None for an image that was attempted but produced none). The lists grow in parallel via [`push_data`],
/// [`note`] and [`hit`]; [`reporting`] prints one line per expected image once the request is done.
#[derive(Default)]
pub struct Report {
    pub data: Vec<Vec<u8>>,
    pub infos: Vec<Option<ImageInfo>>,
}

/// The two fields [`hit`] needs from a cached media: its token count and its canvas. `Media` itself
/// (p3-vision-media-file) carries these plus its key, name and bytes; the engine passes them through.
#[derive(Clone, Copy)]
pub struct MediaHit {
    pub tokens: i64,
    pub fit: Option<(i64, i64)>,
}

thread_local! {
    static CURRENT: RefCell<Option<Report>> = const { RefCell::new(None) };
}

/// Whether a request's debug reporting is active.
pub fn is_reporting() -> bool {
    CURRENT.with(|c| c.borrow().is_some())
}

/// Records one image's raw bytes — the engine appends what it read for each source. A no-op outside a reporting scope.
pub fn push_data(data: Vec<u8>) {
    CURRENT.with(|c| {
        if let Some(report) = c.borrow_mut().as_mut() {
            report.data.push(data);
        }
    });
}

/// `note(info)`: records an image's parsed info — or None for an image that was attempted but produced none.
pub fn note(info: Option<ImageInfo>) {
    CURRENT.with(|c| {
        if let Some(report) = c.borrow_mut().as_mut() {
            report.infos.push(info);
        }
    });
}

/// `hit`: records a cache hit for an image with `tokens` tokens and the `fit` canvas. Python's `hit(media)` reads
/// `media.rows` and `media.fit` and returns the media unchanged; the engine passes those two fields and keeps its own.
pub fn hit(tokens: i64, fit: Option<(i64, i64)>) {
    CURRENT.with(|c| {
        if let Some(report) = c.borrow_mut().as_mut() {
            report.infos.push(Some(ImageInfo {
                tokens,
                ms: 0.0,
                hit: true,
                fit,
            }));
        }
    });
}

/// `record_batch`: records one line per image in a batch the engine encoded together. For each place `i` with key
/// `key`: a named media at that place is a cache hit; otherwise a carried result that produced no parsed info is a
/// cache hit; otherwise the parsed info (or None) is noted as-is.
pub fn record_batch(
    keys: &[Option<String>],
    named: &HashMap<usize, MediaHit>,
    results: &HashMap<String, MediaHit>,
    parsed: &HashMap<String, ImageInfo>,
) {
    if !is_reporting() {
        return;
    }
    for (i, key) in keys.iter().enumerate() {
        if let Some(media) = named.get(&i) {
            hit(media.tokens, media.fit);
        } else if let Some(k) = key.as_ref() {
            let in_results = results.contains_key(k);
            let in_parsed = parsed.contains_key(k);
            if in_results && !in_parsed {
                if let Some(media) = results.get(k) {
                    hit(media.tokens, media.fit);
                }
            } else {
                note(parsed.get(k).copied());
            }
        } else {
            note(None);
        }
    }
}

static FIT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?:^| )fit=([1-9][0-9]{0,8})x([1-9][0-9]{0,8})(?: |$)").expect("valid regex"));

/// `encoded(line)`: parses one encoder reply (`OK <tokens> <w> <h> <ms> [fit=WxH] ...`) into its ImageInfo. Outside a
/// reporting scope only the token count is read (Python's `current.get() is None` path); inside one, the encode time
/// and the fit canvas are too. The engine only ever sends well-formed replies, so a short or malformed line yields
/// zero fields rather than raising.
pub fn encoded(line: &str) -> ImageInfo {
    let words: Vec<&str> = line.split_whitespace().collect();
    let tokens = words.get(1).and_then(|w| w.parse::<i64>().ok()).unwrap_or(0);
    if !is_reporting() {
        return ImageInfo {
            tokens,
            ms: 0.0,
            hit: false,
            fit: None,
        };
    }
    let ms = words.get(4).and_then(|w| w.parse::<f64>().ok()).unwrap_or(0.0);
    let fit = FIT_RE.captures(line).map(|caps| {
        let w = caps.get(1).map_or(0, |m| m.as_str().parse::<i64>().unwrap_or(0));
        let h = caps.get(2).map_or(0, |m| m.as_str().parse::<i64>().unwrap_or(0));
        (w, h)
    });
    ImageInfo {
        tokens,
        ms,
        hit: false,
        fit,
    }
}

const PNG_SIG: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
const GIF87A: [u8; 6] = *b"GIF87a";
const GIF89A: [u8; 6] = *b"GIF89a";
const EXIF_MAGIC: [u8; 6] = *b"Exif\0\0";
/// The EXIF orientation tag: 5-8 turn the image, so the canvas the encoder sees is the swapped size.
const ORIENTATION_TAG: u16 = 274;

/// `_image_size`: an image's pixel dimensions, read from its header. A JPEG whose EXIF orientation is a turn (5-8)
/// reports the swapped size, because that is what the encoder works with. None when the bytes are not a PNG, GIF or
/// JPEG it can read — PIL would answer more formats, but the engine's image path only produces these three.
pub fn image_size(data: &[u8]) -> Option<(i64, i64)> {
    if data.len() >= 8 && data[..8] == PNG_SIG {
        return png_size(data);
    }
    if data.len() >= 10 && (data[..6] == GIF87A || data[..6] == GIF89A) {
        return gif_size(data);
    }
    if data.len() >= 4 && data[0] == 0xff && data[1] == 0xd8 {
        let (w, h, orientation) = jpeg_size(data)?;
        return Some(if (5..=8).contains(&orientation) { (h, w) } else { (w, h) });
    }
    None
}

/// The first chunk is IHDR: length, "IHDR", then width and height, all big-endian.
fn png_size(data: &[u8]) -> Option<(i64, i64)> {
    if data.len() < 24 || data[12..16] != *b"IHDR" {
        return None;
    }
    let w = u32::from_be_bytes([data[16], data[17], data[18], data[19]]) as i64;
    let h = u32::from_be_bytes([data[20], data[21], data[22], data[23]]) as i64;
    Some((w, h))
}

/// The logical screen descriptor follows the six-byte header: width and height, little-endian.
fn gif_size(data: &[u8]) -> Option<(i64, i64)> {
    if data.len() < 10 {
        return None;
    }
    let w = u16::from_le_bytes([data[6], data[7]]) as i64;
    let h = u16::from_le_bytes([data[8], data[9]]) as i64;
    Some((w, h))
}

/// Walks the JPEG's marker segments for the start-of-frame (the stored size) and any APP1 Exif block (the
/// orientation), stopping at the start of the scan. Returns (width, height, orientation), orientation 0 when absent.
fn jpeg_size(data: &[u8]) -> Option<(i64, i64, i64)> {
    if data.len() < 4 || data[0] != 0xff || data[1] != 0xd8 {
        return None;
    }
    let mut orientation = 0i64;
    let mut size: Option<(i64, i64)> = None;
    let mut i = 2usize;
    while i + 1 < data.len() {
        // A marker begins with 0xFF; skip any 0xFF fill bytes.
        while i < data.len() && data[i] == 0xff {
            i += 1;
        }
        if i >= data.len() {
            break;
        }
        let marker = data[i];
        i += 1;
        // Standalone markers carry no length-prefixed payload; EOI ends the walk.
        if marker == 0x01 || (0xd0..=0xd9).contains(&marker) {
            if marker == 0xd9 {
                break;
            }
            continue;
        }
        if i + 2 > data.len() {
            break;
        }
        let len = u16::from_be_bytes([data[i], data[i + 1]]) as usize;
        let payload = i + 2;
        let end = payload + len.saturating_sub(2);
        if end > data.len() {
            break;
        }
        // Start of frame (C0-CF except the entropy-coded DHT/JPG/DAC): precision, height, width, component count.
        if (0xc0..=0xcf).contains(&marker) && !matches!(marker, 0xc4 | 0xc8 | 0xcc) {
            if payload + 5 <= data.len() {
                let h = u16::from_be_bytes([data[payload + 1], data[payload + 2]]) as i64;
                let w = u16::from_be_bytes([data[payload + 3], data[payload + 4]]) as i64;
                size = Some((w, h));
            }
        } else if marker == 0xe1 && payload + 6 <= end && data[payload..payload + 6] == EXIF_MAGIC {
            orientation = exif_orientation(&data[payload + 6..end]);
        }
        i = end;
        if marker == 0xda {
            break; // start of scan: entropy-coded data follows, not more markers
        }
    }
    size.map(|(w, h)| (w, h, orientation))
}

/// Reads the orientation tag out of a TIFF header (the bytes after an APP1's "Exif\0\0"). Returns 0 when the block is
/// missing, malformed, or carries no orientation.
fn exif_orientation(tiff: &[u8]) -> i64 {
    if tiff.len() < 8 {
        return 0;
    }
    let le = match &tiff[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => return 0,
    };
    if read_u16(tiff, 2, le) != 42 {
        return 0;
    }
    let ifd0 = read_u32(tiff, 4, le) as usize;
    if ifd0 + 2 > tiff.len() {
        return 0;
    }
    let count = read_u16(tiff, ifd0, le) as usize;
    for e in 0..count {
        let entry = ifd0 + 2 + e * 12;
        if entry + 12 > tiff.len() {
            return 0;
        }
        if read_u16(tiff, entry, le) == ORIENTATION_TAG {
            // Orientation is a single SHORT; its value sits in the first two bytes of the entry's value field.
            if read_u16(tiff, entry + 2, le) == 3 {
                return read_u16(tiff, entry + 8, le) as i64;
            }
            return 0;
        }
    }
    0
}

fn read_u16(b: &[u8], at: usize, le: bool) -> u16 {
    if at + 2 > b.len() {
        return 0;
    }
    if le {
        u16::from_le_bytes([b[at], b[at + 1]])
    } else {
        u16::from_be_bytes([b[at], b[at + 1]])
    }
}

fn read_u32(b: &[u8], at: usize, le: bool) -> u32 {
    if at + 4 > b.len() {
        return 0;
    }
    let x = [b[at], b[at + 1], b[at + 2], b[at + 3]];
    if le {
        u32::from_le_bytes(x)
    } else {
        u32::from_be_bytes(x)
    }
}

/// Python's `round`: the nearest integer, with halves going to the even neighbour (Rust's `f64::round` instead sends
/// halves away from zero, which would report a different percentage on an exact half).
fn round_half_even(x: f64) -> i64 {
    let floor = x.floor();
    let frac = x - floor;
    if frac > 0.5 {
        (floor + 1.0) as i64
    } else if frac < 0.5 {
        floor as i64
    } else {
        let lo = floor as i64;
        if lo % 2 == 0 {
            lo
        } else {
            lo + 1
        }
    }
}

/// One image's `--debug` line — and a second warning line when the canvas keeps under half its pixels. `data` is the
/// image's raw bytes (None when only the media's name is known, so its size cannot be read); `info` is its parsed info
/// (None when it produced none); `refused` marks the source whose read failed.
pub fn image_debug_lines(n: usize, data: Option<&[u8]>, info: Option<&ImageInfo>, refused: bool) -> Vec<String> {
    let size = data.and_then(image_size);
    let canvas = info.and_then(|i| i.fit);
    let shown = canvas.map_or_else(|| "?".to_string(), |c| format!("{}x{}", c.0, c.1));
    let tokens = info.map_or_else(|| "?".to_string(), |i| i.tokens.to_string());
    let mut fields = vec![
        format!("[server] image {n}"),
        format!(
            "size={}",
            size.map_or_else(|| "?".to_string(), |s| format!("{}x{}", s.0, s.1))
        ),
        format!("canvas={shown}"),
        format!("tokens={tokens}"),
    ];
    if let Some(i) = info {
        if i.hit {
            fields.push("cache=hit".to_string());
        }
    }
    let ms = info.map_or(0.0, |i| i.ms);
    fields.push(format!("ms={ms:.1}"));
    let kept = match (size, canvas) {
        (Some(s), Some(c)) if s.0 > 0 && s.1 > 0 => {
            Some(round_half_even((c.0 * c.1 * 100) as f64 / (s.0 * s.1) as f64))
        }
        _ => None,
    };
    if let Some(k) = kept {
        if k != 100 {
            fields.push(format!("scaled={k}%"));
        }
    }
    if refused {
        fields.push("status=refused".to_string());
    }
    let mut lines = vec![fields.join(" ")];
    if let (Some(_), Some(k), Some(s), Some(c)) = (info, kept, size, canvas) {
        if k < 50 {
            lines.push(format!(
                "[server] warning: image {n} is {}x{} and the canvas keeps {k}% of its pixels ({}x{}); \
                 fine detail in it may be lost",
                s.0, s.1, c.0, c.1
            ));
        }
    }
    lines
}

/// Every debug line for one request: one (or two, with the low-detail warning) per image `count` names. Mirrors the
/// `reporting` finally block — `refused_source` is the place whose read failed, and an image whose info slot is None
/// is refused too.
pub fn report_lines(
    count: usize,
    data: &[Vec<u8>],
    infos: &[Option<ImageInfo>],
    refused_source: Option<usize>,
) -> Vec<String> {
    let mut lines = Vec::new();
    for i in 0..count {
        let info = infos.get(i).copied().flatten();
        let refused = refused_source == Some(i) || infos.get(i).map_or(false, |slot| slot.is_none());
        let data = data.get(i).map(|d| d.as_slice());
        lines.extend(image_debug_lines(i + 1, data, info.as_ref(), refused));
    }
    lines
}

/// `reporting(count)`: scope one request's per-image debug output. `body` encodes `count` images, noting each via
/// [`hit`]/[`note`] and appending each read source via [`push_data`]; when `body` fails with the engine's value error
/// (an image read refused) and no image was encoded yet, the source being read is marked refused. Every path —
/// success, refusal, or another error — prints the per-image lines on the way out, exactly as Python's `finally`.
pub fn reporting<T, E>(
    count: usize,
    body: impl FnOnce() -> Result<T, E>,
    is_value_error: impl Fn(&E) -> bool,
) -> Result<T, E> {
    reporting_with(count, |line| println!("{line}"), body, is_value_error)
}

/// [`reporting`] with the line sink made explicit, so tests — and any consumer that is not stdout — can capture the
/// lines. Restores the previous report on the way out, so nested scopes behave as Python's ContextVar does.
pub fn reporting_with<T, E>(
    count: usize,
    mut emit: impl FnMut(String),
    body: impl FnOnce() -> Result<T, E>,
    is_value_error: impl Fn(&E) -> bool,
) -> Result<T, E> {
    let previous = CURRENT.with(|c| c.borrow_mut().replace(Report::default()));
    let result = body();
    let mut refused_source = None;
    if let Err(e) = &result {
        if is_value_error(e) {
            CURRENT.with(|c| {
                let bound = c.borrow();
                let report = bound.as_ref().expect("report is set");
                // Only the source being read failed: nothing was encoded yet and fewer sources were read than expected.
                if report.infos.is_empty() && report.data.len() < count {
                    refused_source = Some(report.data.len());
                }
            });
        }
    }
    let report = CURRENT
        .with(|c| std::mem::replace(&mut *c.borrow_mut(), previous))
        .unwrap_or_default();
    for line in report_lines(count, &report.data, &report.infos, refused_source) {
        emit(line);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A minimal PNG header carrying `w` x `h`: signature, an IHDR chunk, and the dimensions. The port reads only the
    /// signature and IHDR's width/height, so the chunk's remaining fields are filler.
    fn png_fixture(w: i64, h: i64) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(&PNG_SIG);
        v.extend_from_slice(&13u32.to_be_bytes()); // IHDR length
        v.extend_from_slice(b"IHDR");
        v.extend_from_slice(&(w as u32).to_be_bytes());
        v.extend_from_slice(&(h as u32).to_be_bytes());
        v.extend_from_slice(&[0x08, 0x02, 0x00, 0x00, 0x00]); // depth, colour type, compression, filter, interlace
        v.extend_from_slice(&[0x00, 0x00, 0x00, 0x00]); // CRC, which the port does not check
        v
    }

    /// A minimal GIF: the six-byte header, then the logical screen descriptor's little-endian width and height.
    fn gif_fixture(w: i64, h: i64) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(&GIF89A);
        v.extend_from_slice(&(w as u16).to_le_bytes());
        v.extend_from_slice(&(h as u16).to_le_bytes());
        v.extend_from_slice(&[0x00, 0x00, 0x00]); // packed field, background colour, pixel aspect
        v
    }

    /// A minimal JPEG: SOI, an APP1 Exif block carrying `orientation`, a baseline start-of-frame holding the stored
    /// `w` x `h`, and EOI. The port reads the stored size and the orientation, then swaps for a turn.
    fn jpeg_fixture(w: i64, h: i64, orientation: i64) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(&[0xff, 0xd8]); // SOI
        // APP1: "Exif\0\0" then a little-endian TIFF header with one IFD entry — tag 274, a SHORT, value `orientation`.
        let mut tiff = Vec::new();
        tiff.extend_from_slice(b"II");
        tiff.extend_from_slice(&42u16.to_le_bytes());
        tiff.extend_from_slice(&8u32.to_le_bytes()); // IFD0 at offset 8
        tiff.extend_from_slice(&1u16.to_le_bytes()); // one entry
        tiff.extend_from_slice(&ORIENTATION_TAG.to_le_bytes());
        tiff.extend_from_slice(&3u16.to_le_bytes()); // type SHORT
        tiff.extend_from_slice(&1u32.to_le_bytes()); // count 1
        tiff.extend_from_slice(&(orientation as u16).to_le_bytes());
        tiff.extend_from_slice(&0u16.to_le_bytes()); // value padding
        tiff.extend_from_slice(&0u32.to_le_bytes()); // no next IFD
        let mut app1 = Vec::new();
        app1.extend_from_slice(&EXIF_MAGIC);
        app1.extend_from_slice(&tiff);
        v.extend_from_slice(&[0xff, 0xe1]);
        v.extend_from_slice(&((app1.len() + 2) as u16).to_be_bytes());
        v.extend_from_slice(&app1);
        // Start of frame 0: precision, height, width, three components.
        let mut sof = vec![0x08u8];
        sof.extend_from_slice(&(h as u16).to_be_bytes());
        sof.extend_from_slice(&(w as u16).to_be_bytes());
        sof.push(0x03);
        sof.extend_from_slice(&[0x01, 0x22, 0x00, 0x02, 0x11, 0x01, 0x03, 0x11, 0x01]);
        v.extend_from_slice(&[0xff, 0xc0]);
        v.extend_from_slice(&((sof.len() + 2) as u16).to_be_bytes());
        v.extend_from_slice(&sof);
        v.extend_from_slice(&[0xff, 0xd9]); // EOI
        v
    }

    #[test]
    fn png_gif_and_jpeg_sizes() {
        assert_eq!(image_size(&png_fixture(1920, 1080)), Some((1920, 1080)));
        assert_eq!(image_size(&gif_fixture(640, 480)), Some((640, 480)));
        assert_eq!(image_size(&jpeg_fixture(800, 600, 1)), Some((800, 600)));
        assert_eq!(image_size(b"not an image at all"), None);
        assert_eq!(image_size(b""), None);
        assert_eq!(image_size(&[0xff, 0xd8]), None); // SOI only, no size segment
    }

    #[test]
    fn jpeg_orientation_five_to_eight_swap() {
        for o in [1, 2, 3, 4] {
            assert_eq!(image_size(&jpeg_fixture(32, 64, o)), Some((32, 64)), "orientation {o}");
        }
        for o in [5, 6, 7, 8] {
            assert_eq!(image_size(&jpeg_fixture(32, 64, o)), Some((64, 32)), "orientation {o}");
        }
    }

    #[test]
    fn kept_rounds_half_to_even_like_python() {
        assert_eq!(round_half_even(0.5), 0);
        assert_eq!(round_half_even(1.5), 2);
        assert_eq!(round_half_even(2.5), 2);
        assert_eq!(round_half_even(3.5), 4);
        assert_eq!(round_half_even(3.7), 4);
        assert_eq!(round_half_even(3.4), 3);
        assert_eq!(round_half_even(100.0), 100);
    }

    #[test]
    fn no_fit_leaves_the_canvas_unknown() {
        let img = png_fixture(1920, 1080);
        let info = ImageInfo { tokens: 1296, ms: 5.0, hit: false, fit: None };
        let lines = image_debug_lines(1, Some(&img), Some(&info), false);
        assert!(lines[0].contains("canvas=?"), "{}", lines[0]);
        assert!(lines[0].contains("size=1920x1080"), "{}", lines[0]);
        assert!(lines[0].contains("tokens=1296"), "{}", lines[0]);
        assert!(lines[0].contains("ms=5.0"), "{}", lines[0]);
    }

    #[test]
    fn a_full_canvas_is_one_line() {
        let img = png_fixture(1920, 1080);
        let info = ImageInfo { tokens: 1296, ms: 5.0, hit: false, fit: Some((1920, 1080)) };
        let lines = image_debug_lines(1, Some(&img), Some(&info), false);
        assert_eq!(lines, vec!["[server] image 1 size=1920x1080 canvas=1920x1080 tokens=1296 ms=5.0"]);
    }

    #[test]
    fn a_small_canvas_warns() {
        let img = png_fixture(1920, 1080);
        let info = ImageInfo { tokens: 1296, ms: 5.0, hit: false, fit: Some((320, 240)) };
        let lines = image_debug_lines(1, Some(&img), Some(&info), false);
        assert_eq!(lines.len(), 2);
        assert!(lines[0].contains("scaled=4%"), "{}", lines[0]);
        assert!(lines[1].contains("warning: image 1"), "{}", lines[1]);
        assert!(lines[1].contains("keeps 4%"), "{}", lines[1]);
    }

    #[test]
    fn a_rotated_jpeg_reports_the_swapped_size() {
        let img = jpeg_fixture(32, 64, 6);
        let info = ImageInfo { tokens: 1296, ms: 5.0, hit: false, fit: Some((1920, 1080)) };
        let lines = image_debug_lines(1, Some(&img), Some(&info), false);
        assert!(lines[0].contains("size=64x32"), "{}", lines[0]);
    }

    #[test]
    fn cache_hit_and_refused_are_marked() {
        let img = png_fixture(64, 64);
        let info = ImageInfo { tokens: 4, ms: 0.0, hit: true, fit: Some((64, 64)) };
        let lines = image_debug_lines(1, Some(&img), Some(&info), false);
        assert!(lines[0].contains("cache=hit"), "{}", lines[0]);
        let refused = image_debug_lines(2, None, None, true);
        assert_eq!(refused, vec!["[server] image 2 size=? canvas=? tokens=? ms=0.0 status=refused"]);
    }

    #[test]
    fn a_named_hit_keeps_its_canvas_without_bytes() {
        // The canvas and tokens survive when only the media's name remains, so the size cannot be read.
        let info = ImageInfo { tokens: 7, ms: 0.0, hit: true, fit: Some((64, 48)) };
        let lines = image_debug_lines(1, None, Some(&info), false);
        assert_eq!(lines, vec!["[server] image 1 size=? canvas=64x48 tokens=7 cache=hit ms=0.0"]);
    }

    #[test]
    fn encoded_reads_the_engine_reply() {
        // Outside a reporting scope only the token count is read.
        let info = encoded("OK 1296 48 27 5.0");
        assert_eq!(info, ImageInfo { tokens: 1296, ms: 0.0, hit: false, fit: None });
        // Inside one, the encode time and the fit canvas are too.
        reporting_with(
            0,
            |_| {},
            || -> Result<(), ()> {
                let info = encoded("OK 1296 48 27 5.0 fit=1920x1080 media=42");
                assert_eq!(info.tokens, 1296);
                assert_eq!(info.ms, 5.0);
                assert_eq!(info.fit, Some((1920, 1080)));
                let small = encoded("OK 1296 48 27 5.0 fit=320x240");
                assert_eq!(small.fit, Some((320, 240)));
                Ok(())
            },
            |_| false,
        )
        .unwrap();
    }

    #[test]
    fn recording_outside_a_scope_is_a_no_op() {
        assert!(!is_reporting());
        push_data(vec![1, 2, 3]);
        note(Some(ImageInfo { tokens: 1, ms: 0.0, hit: false, fit: None }));
        hit(2, None);
        assert!(!is_reporting());
    }

    #[test]
    fn reporting_marks_the_source_that_failed() {
        let captured = std::cell::RefCell::new(Vec::new());
        let result: Result<(), ()> = reporting_with(
            2,
            |line| captured.borrow_mut().push(line),
            || {
                push_data(png_fixture(64, 64)); // the first image's bytes were read
                Err(()) // the second image's source failed
            },
            |_| true,
        );
        assert!(result.is_err());
        let lines = captured.borrow();
        assert_eq!(lines.len(), 2);
        assert!(!lines[0].contains("refused"), "{}", lines[0]);
        assert!(lines[0].contains("size=64x64"), "{}", lines[0]);
        assert!(lines[1].contains("status=refused"), "{}", lines[1]);
        assert!(lines[1].contains("size=?"), "{}", lines[1]);
    }

    #[test]
    fn a_non_value_error_marks_nothing_refused() {
        let captured = std::cell::RefCell::new(Vec::new());
        let result: Result<(), ()> = reporting_with(
            2,
            |line| captured.borrow_mut().push(line),
            || {
                push_data(png_fixture(64, 64));
                Err(())
            },
            |_| false, // not the engine's value error
        );
        assert!(result.is_err());
        let lines = captured.borrow();
        assert!(lines.iter().all(|l| !l.contains("refused")), "{:?}", lines);
    }

    #[test]
    fn hit_and_note_record_to_the_report() {
        let captured = std::cell::RefCell::new(Vec::new());
        reporting_with(
            2,
            |line| captured.borrow_mut().push(line),
            || -> Result<(), ()> {
                push_data(png_fixture(64, 64));
                push_data(png_fixture(32, 32));
                hit(4, Some((64, 64)));
                note(Some(ImageInfo { tokens: 8, ms: 1.0, hit: false, fit: Some((32, 32)) }));
                Ok(())
            },
            |_| false,
        )
        .unwrap();
        let lines = captured.borrow();
        assert_eq!(lines.len(), 2);
        assert!(lines[0].contains("cache=hit"), "{}", lines[0]);
        assert!(lines[0].contains("tokens=4"), "{}", lines[0]);
        assert!(lines[1].contains("tokens=8"), "{}", lines[1]);
        assert!(!lines[1].contains("cache=hit"), "{}", lines[1]);
    }

    #[test]
    fn record_batch_hits_and_notes() {
        let captured = std::cell::RefCell::new(Vec::new());
        reporting_with(
            3,
            |line| captured.borrow_mut().push(line),
            || -> Result<(), ()> {
                let keys = vec![None, Some("carry".to_string()), Some("fresh".to_string())];
                let mut named: HashMap<usize, MediaHit> = HashMap::new();
                named.insert(0, MediaHit { tokens: 5, fit: Some((16, 16)) });
                let mut results: HashMap<String, MediaHit> = HashMap::new();
                results.insert("carry".to_string(), MediaHit { tokens: 9, fit: Some((32, 32)) });
                let mut parsed: HashMap<String, ImageInfo> = HashMap::new();
                parsed.insert("fresh".to_string(), ImageInfo { tokens: 13, ms: 2.0, hit: false, fit: Some((64, 64)) });
                record_batch(&keys, &named, &results, &parsed);
                Ok(())
            },
            |_| false,
        )
        .unwrap();
        let lines = captured.borrow();
        // Place 0 is a named hit, place 1 a carried hit, place 2 the freshly parsed info.
        assert!(lines[0].contains("tokens=5") && lines[0].contains("cache=hit"), "{}", lines[0]);
        assert!(lines[1].contains("tokens=9") && lines[1].contains("cache=hit"), "{}", lines[1]);
        assert!(lines[2].contains("tokens=13") && !lines[2].contains("cache=hit"), "{}", lines[2]);
    }
}