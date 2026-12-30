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
