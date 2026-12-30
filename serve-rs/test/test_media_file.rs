use super::*;

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "basalt-media-{}-{}",
        tag,
        uuid::Uuid::new_v4().simple()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn image(key: &str, tokens: i64, blob: Option<Vec<u8>>) -> Media {
    Media {
        key: key.to_string(),
        name: format!("{key}0123456789abcdef"),
        rows: Rows::Image(tokens),
        blob,
        fit: None,
    }
}

#[test]
fn video_rows_reads_the_reply() {
    assert_eq!(
        video_rows("OK 3 3 2 12 0.3,1.5,2.4"),
        VideoRows {
            groups: 3,
            rows: 6,
            times: vec![0.3, 1.5, 2.4]
        }
    );
    // The reference's doubles, from the engine test.
    assert_eq!(
        video_rows("OK 2 3 4 100 0.25,1.375"),
        VideoRows {
            groups: 2,
            rows: 12,
            times: vec![0.25, 1.375]
        }
    );
}

#[test]
fn media_head_round_trips() {
    let head = pack_media_head(3, 6, "abcdef0123456789ffff");
    let (magic, parts, rows, zero, identity) = unpack_media_head(&head).unwrap();
    assert_eq!(magic, MEDIA_MAGIC);
    assert_eq!(parts, 3);
    assert_eq!(rows, 6);
    assert_eq!(zero, 0);
    assert_eq!(identity, u64::from_str_radix("abcdef0123456789", 16).unwrap());
    assert_eq!(unpack_media_head(&head[..10]), None);
}

#[test]
fn the_identity_uses_only_the_first_sixteen_hex_characters() {
    let head = pack_media_head(1, 7, "0123456789abcdef0000000000000000");
    let (_, _, _, _, identity) = unpack_media_head(&head).unwrap();
    assert_eq!(identity, u64::from_str_radix("0123456789abcdef", 16).unwrap());
}

#[test]
fn a_media_with_bytes_records_zero_rows_and_follows_them() {
    let media = vec![image("aa", 7, Some(b"sve".to_vec()))];
    let data = media_file_bytes(&media);
    assert_eq!(data.len(), MEDIA_HEAD_SIZE + 3);
    let (_, parts, rows, _, _) = unpack_media_head(&data).unwrap();
    assert_eq!((parts, rows), (1, 0)); // rows field is 0: the bytes follow
    assert_eq!(&data[MEDIA_HEAD_SIZE..], b"sve");
}

#[test]
fn a_media_named_by_its_head_alone_carries_its_rows() {
    let video = Media {
        key: "bb".to_string(),
        name: "bbbb0123456789abcdef".to_string(),
        rows: Rows::Video(VideoRows {
            groups: 3,
            rows: 6,
            times: vec![0.3, 1.5, 2.4],
        }),
        blob: None,
        fit: None,
    };
    let data = media_file_bytes(&[video]);
    assert_eq!(data.len(), MEDIA_HEAD_SIZE); // no bytes follow
    let (_, parts, rows, _, _) = unpack_media_head(&data).unwrap();
    assert_eq!((parts, rows), (3, 6));
}

#[test]
fn raw_keys_trim_keeps_the_latest() {
    let mut keys = RawKeys::new();
    for n in 0..300 {
        keys.set(format!("k{n}"), format!("v{n}"));
    }
    assert_eq!(keys.len(), 300);
    trim_raw_keys(&mut keys);
    assert_eq!(keys.len(), RAW_KEYS_MAX);
    // The oldest 44 are gone; the latest 256 remain, in order.
    assert_eq!(keys.get("k0"), None);
    assert_eq!(keys.get("k43"), None);
    assert_eq!(keys.get("k44"), Some("v44"));
    assert_eq!(keys.get("k299"), Some("v299"));
}

#[test]
fn an_update_keeps_its_place_so_it_is_not_dropped_first() {
    let mut keys = RawKeys::new();
    keys.set("old".to_string(), "v1".to_string());
    for n in 0..RAW_KEYS_MAX {
        keys.set(format!("k{n}"), format!("v{n}"));
    }
    // "old" was updated after insertion but keeps its first place, so trimming drops it before the fresh keys.
    keys.set("old".to_string(), "v2".to_string());
    assert_eq!(keys.get("old"), Some("v2"));
    trim_raw_keys(&mut keys);
    assert_eq!(keys.get("old"), None);
    assert_eq!(keys.get("k0"), Some("v0"));
}

#[test]
fn read_media_is_a_bounded_lru() {
    // The Python test: with the bound at 3, noting [n, 0] five times over leaves ["3", "4", "0"].
    let read = ReadMedia::with_max(3);
    for n in 0..5 {
        read.note(&[
            image(&n.to_string(), 7, None),
            image("0", 7, None),
        ]);
    }
    assert_eq!(read.keys(), vec!["3", "4", "0"]);
}

#[test]
fn read_media_gets_and_clears() {
    let read = ReadMedia::new();
    read.note(&[image("aa", 7, Some(b"x".to_vec()))]);
    let found = read.get("aa").unwrap();
    assert_eq!(found.key, "aa");
    assert_eq!(found.blob, Some(b"x".to_vec()));
    assert_eq!(read.get("missing").is_none(), true);
    read.clear();
    assert_eq!(read.keys(), Vec::<String>::new());
}

#[test]
fn a_written_file_is_read_back_and_noted() {
    let dir = temp_dir("write");
    let media = vec![
        image("aa", 7, Some(b"sve".to_vec())),
        image("bb", 9, None),
    ];
    let file = MediaFile::write(&media, &dir).unwrap();
    // The file carries the first media's bytes and names the second by its head.
    let data = std::fs::read(&file.path).unwrap();
    assert_eq!(data.len(), (MEDIA_HEAD_SIZE + 3) + MEDIA_HEAD_SIZE);
    // read() notes the media (bytes dropped) into the engine's memory.
    let seen = ReadMedia::new();
    file.read(&seen);
    assert!(seen.get("aa").is_some());
    assert!(seen.get("bb").is_some());
    assert_eq!(seen.get("aa").unwrap().blob, None);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn with_rows_marks_the_places_that_carry_bytes() {
    let dir = temp_dir("withrows");
    let media = vec![image("aa", 7, None), image("bb", 9, Some(b"sve".to_vec()))];
    let file = MediaFile::write(&media, &dir).unwrap();
    assert_eq!(file.with_rows, HashSet::from([1]));
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn the_refusals_places_are_parsed() {
    assert_eq!(
        MediaFile::needed_places("media rows needed 0,1"),
        Some(HashSet::from([0, 1]))
    );
    assert_eq!(MediaFile::needed_places("media rows needed 2"), Some(HashSet::from([2])));
    assert_eq!(MediaFile::needed_places("another refusal"), None);
}

#[test]
fn supply_asks_for_only_what_the_file_lacks() {
    let dir = temp_dir("supply");
    let media = vec![image("aa", 7, Some(b"sve".to_vec())), image("bb", 9, None)];
    let file = MediaFile::write(&media, &dir).unwrap();
    // The file carries place 0; asking for place 0 alone is nothing new, so nothing is supplied.
    assert_eq!(file.places_to_supply("media rows needed 0"), None);
    // Asking for place 1 (which the file names but does not carry) supplies place 1 alongside the carried 0.
    assert_eq!(
        file.places_to_supply("media rows needed 1"),
        Some(HashSet::from([0, 1]))
    );
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn the_manifest_writes_its_verified_bytes() {
    let dir = temp_dir("manifest");
    let path = dir.join("verified.sve");
    let invalidated = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let flag = std::sync::Arc::clone(&invalidated);
    let manifest = MediaManifest {
        path: path.clone(),
        blobs: vec![b"aa".to_vec(), b"bb".to_vec(), b"cc".to_vec()],
        invalidate: Box::new(move || flag.store(true, std::sync::atomic::Ordering::SeqCst)),
    };
    let written = manifest.legacy_path().unwrap();
    assert_eq!(written, &path);
    assert_eq!(std::fs::read(&path).unwrap(), b"aabbcc");
    assert!(invalidated.load(std::sync::atomic::Ordering::SeqCst));
    std::fs::remove_dir_all(&dir).ok();
}
