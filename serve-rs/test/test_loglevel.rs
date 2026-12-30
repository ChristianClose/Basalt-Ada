use super::*;

fn read(reader: &mut LevelReader, lines: &[&str]) -> Vec<&'static str> {
    lines.iter().map(|line| reader.read(line)).collect()
}

#[test]
fn engine_markers() {
    let mut reader = LevelReader::new();
    assert_eq!(
        read(
            &mut reader,
            &[
                "basalt generate: ready",
                "basalt generate: warning: low",
                "basalt serve: error: x",
                "basalt: error: CUDA out of memory",
                "basalt batch adapt: window 3: 2 swaps",
                "basalt-bench: warning: NVML is unavailable",
            ]
        ),
        vec![INFO, WARN, ERR, ERR, INFO, WARN]
    );
}

#[test]
fn a_stamp_before_the_line_changes_nothing() {
    let mut reader = LevelReader::new();
    assert_eq!(
        read(
            &mut reader,
            &[
                "11-26 09:15:02 basalt serve: warning: low",
                "11-26 09:15:03 basalt serve: ready",
                "11-26 09:15:04 Traceback (most recent call last):",
                "11-26 09:15:04   File x",
                "11-26 09:15:04 ValueError: x",
                "11-26 09:15:05 basalt serve: ready",
            ]
        ),
        vec![WARN, INFO, ERR, ERR, ERR, INFO]
    );
    let e = engine_line("11-26 09:15:02 basalt serve: warning: low").unwrap();
    assert_eq!((e.tag.as_str(), e.level, e.text.as_str()), ("basalt serve", WARN, "low"));
}

#[test]
fn older_engine_markers() {
    let mut reader = LevelReader::new();
    assert_eq!(
        read(&mut reader, &["basalt error: boom", "basalt warning: slow disk"]),
        vec![ERR, WARN]
    );
}

#[test]
fn words_decide_nothing() {
    for text in [
        "basalt serve: no error, 0 failures",
        "basalt generate: failed over to the CPU path",
        "basalt load: cuda0 10 100",
        "basalt serve: prompt 5 tokens = 0 reused, error=0",
        "request failed with a timeout",
        "WARNING: low on RAM",
        "CUDA error: out of memory",
        "a fatal exception was aborted",
        "[server] stuck? no, retrying is not a marker",
    ] {
        let mut reader = LevelReader::new();
        assert_eq!(read(&mut reader, &[text]), vec![INFO], "{text}");
    }
}

#[test]
fn server_markers() {
    let mut reader = LevelReader::new();
    assert_eq!(
        read(
            &mut reader,
            &[
                "[server] ready",
                "[server] warning: no API key",
                "[server] error: boom",
                "[server] error-free run",
            ]
        ),
        vec![INFO, WARN, ERR, INFO]
    );
}

#[test]
fn a_traceback_is_an_error_to_its_last_line() {
    let mut reader = LevelReader::new();
    assert_eq!(
        read(
            &mut reader,
            &[
                "ready",
                "Traceback (most recent call last):",
                "  File \"x.py\", line 3, in f",
                "    g()",
                "ValueError: nope",
                "[server] ready",
            ]
        ),
        vec![INFO, ERR, ERR, ERR, ERR, INFO]
    );
    let mut reader = LevelReader::new();
    assert_eq!(
        read(
            &mut reader,
            &[
                "Traceback (most recent call last):",
                "  x",
                "KeyError: 1",
                "During handling of the above exception, another exception occurred:",
                "Traceback (most recent call last):",
                "  y",
                "OSError: 2",
                "ok",
            ]
        ),
        vec![ERR, ERR, ERR, ERR, ERR, ERR, ERR, INFO]
    );
}

#[test]
fn engine_line_parts() {
    let e = engine_line("basalt mtp: warning: the draft head over 5 tokens").unwrap();
    assert_eq!(
        (e.tag.as_str(), e.level, e.text.as_str()),
        ("basalt mtp", WARN, "the draft head over 5 tokens")
    );
    assert_eq!(
        engine_line("basalt error: x"),
        Some(EngineLine {
            tag: "basalt".to_string(),
            level: ERR,
            text: "x".to_string(),
        })
    );
    assert_eq!(engine_line("CUDA error: x"), None);
    assert_eq!(engine_line("  chunk share 0.50: 12 ms"), None);
}
