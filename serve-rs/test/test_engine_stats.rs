use super::*;

/// Mirrors `test_parallel_slots.py::test_windows_of_a_request_in_several_runs_add_up`: a solo
/// admission's window and a slot's windows both count, and an older engine's countless BDONE
/// never inherits the earlier run's windows.
#[test]
fn windows_of_a_request_in_several_runs_add_up() {
    let mut state = RunState::default();
    let mut carry = [0i64; 3];
    // The admission (a solo DONE): one window, no drafts.
    state.parse_done(
        "DONE 1 10 1.0 2.0 length 0 0 0 0 0 0 0 0.0 10 0 1",
        None,
        None,
    );
    assert_eq!(state.last.windows, Some(1));
    state.carry_drafts(&mut carry, false); // carry the admission's counts
    // The slot: six windows, 20 accepted / 40 offered.
    state.bdone_last(&["BDONE", "0", "30", "stop", "9.0", "20", "40", "6"]);
    state.carry_drafts(&mut carry, true); // fold them in at the request's last run
    assert_eq!(state.last.windows, Some(7)); // 6 + the admission's 1
    assert_eq!(
        (state.last.drafts_accepted, state.last.drafts_offered),
        (Some(20), Some(40))
    );
    // An older engine sends no windows: the count is unknown, never the earlier run's.
    state.bdone_last(&["BDONE", "0", "30", "stop", "9.0", "20", "40"]);
    assert_eq!(state.last.windows, None);
}

/// Mirrors `test_bdone_carries_the_ssd_lookups`: BDONE carries the SSD lookup counts, and an
/// older engine's countless BDONE never inherits the admission's file_reads.
#[test]
fn bdone_carries_the_ssd_lookups() {
    let mut state = RunState::default();
    state.parse_done(
        "DONE 1 10 1.0 2.0 length 0 0 0 0 0 0 5 0.0 10 0 1",
        None,
        None,
    );
    assert_eq!(state.last.file_reads, Some(5)); // the admission's SSD lookups
    state.bdone_last(&[
        "BDONE", "0", "30", "stop", "9.0", "20", "40", "6", "100", "200", "10", "37",
    ]);
    assert_eq!(
        (state.last.lookups, state.last.offloaded, state.last.file_reads),
        (Some(200), Some(10), Some(37))
    );
    state.bdone_last(&[
        "BDONE", "0", "30", "stop", "9.0", "20", "40", "6", "100", "200", "10",
    ]);
    assert_eq!(state.last.file_reads, None, "an older engine: none, never the admission's");
}

/// Mirrors `test_deferred_prompt_read_ms_on_bdone_folds_into_prompt_ms`: the prompt-read ms a
/// run defers to its BDONE (field 12) accumulates into `read_ms` and becomes `prompt_ms` at the
/// request's last run.
#[test]
fn deferred_prompt_read_ms_on_bdone_folds_into_prompt_ms() {
    let mut state = RunState::default();
    let last0_gen = state.last_gen; // the pre-request `last`, before this request's first run
    let mut carry = [0i64; 3];
    let mut first = Vec::new();
    state.parse_done(
        "DONE 0 8 0.5 0.0 length 0 0 0 0 0 0 0 0.0 1 0 1",
        None,
        None,
    );
    state.bdone_last(&[
        "BDONE", "0", "20", "stop", "80.0", "10", "15", "4", "12", "16", "1", "37", "32.5",
    ]);
    assert_eq!(state.last.file_reads, Some(37));
    assert_eq!(state.read_ms, 33.0); // 0.5 from the DONE + 32.5 deferred on the BDONE
    state.carry_run(&mut carry, &mut first, last0_gen, true);
    assert!((state.last.prompt_ms.unwrap() - 33.0).abs() < 1e-9);
    assert!((state.last.decode_ms.unwrap() - 80.0).abs() < 1e-9);
}

/// A slot's draft counts come from its BDONE; an older engine's countless BDONE reads None,
/// never an earlier slot's (Python `_note_bdone`).
#[test]
fn a_slots_draft_counts_come_from_its_bdone() {
    let mut slot_drafts = HashMap::new();
    // BDONE <slot> <n> <fin> <ms> <accepted> <offered>
    note_bdone(&mut slot_drafts, 0, &["BDONE", "0", "3", "stop", "1.0", "3", "10"], 100.0);
    note_bdone(&mut slot_drafts, 1, &["BDONE", "1", "4", "stop", "2.0", "4", "20"], 101.0);
    assert_eq!(slot_drafts[&0].accepted, Some(3));
    assert_eq!(slot_drafts[&0].offered, Some(10));
    assert_eq!(slot_drafts[&0].at, 100.0);
    assert_eq!(slot_drafts[&1].offered, Some(20));
    // An older engine sends no counts: both read None, never an earlier slot's.
    note_bdone(&mut slot_drafts, 2, &["BDONE", "2", "1", "stop", "1.0"], 102.0);
    assert_eq!(slot_drafts[&2].accepted, None);
    assert_eq!(slot_drafts[&2].offered, None);
}

/// The first run's `reused` is kept and reported at the request's last run instead of being
/// lost when the last run replaces `last` (Python `_note_first_reused` / `_carry_run`).
#[test]
fn the_first_runs_reuse_is_reported_at_the_requests_last_run() {
    let mut state = RunState::default();
    let last0_gen = state.last_gen;
    let mut carry = [0i64; 3];
    let mut first = Vec::new();
    // The first run (solo) reports its reused prefix; keep it for the request's last run.
    state.parse_done("DONE 5 100 10.0 20.0 stop 0 0 42", None, None);
    state.carry_run(&mut carry, &mut first, last0_gen, false);
    assert_eq!(first, vec![42]);
    assert_eq!(state.last.reused, Some(42));
    // The last run replaces `last`; the carried reuse is reported on it, not lost.
    state.parse_done("DONE 7 100 10.0 30.0 stop 0 0 0", None, None);
    state.carry_run(&mut carry, &mut first, last0_gen, true);
    assert_eq!(state.last.reused, Some(42), "the first run's reuse, reported at the last run");
    assert!(first.is_empty());
}

/// A `DONE` line with a deferred read (field 17) sums `net_read` across runs (Python
/// `_parse_done`'s `len(f) >= 18` branch).
#[test]
fn a_deferred_read_summes_net_read_across_runs() {
    let mut state = RunState::default();
    // Two runs, each deferring a 10-prompt / 4.0-ms read.
    state.parse_done("DONE 1 10 1.0 2.0 length 0 0 0 0 0 0 0 0.0 10 0 1 4.0", None, None);
    assert_eq!(state.net_read, Some((4.0, 10)));
    assert_eq!(state.last.read_ms, Some(4.0));
    assert_eq!(state.last.read_n, Some(10));
    state.parse_done("DONE 1 10 1.0 2.0 length 0 0 0 0 0 0 0 0.0 6 0 1 2.5", None, None);
    assert_eq!(state.net_read, Some((6.5, 16)));
    assert_eq!(state.last.read_ms, Some(2.5));
    assert_eq!(state.last.read_n, Some(6));
}

/// Mirrors `test_prompt_progress.py::test_resume_and_pp_lines`: a RESUME's `cache` survives the
/// PP/PL lines that merge `read`/`total`/`ms` into the same dict, the engine-level `progress`
/// follows the last line, and `_reset_read` clears only the thread-local state.
#[test]
fn resume_and_pp_and_pl_lines_merge_into_the_progress_dict() {
    let mut progress = PromptProgress::default();
    progress.note_resume("RESUME 30");
    progress.note_read(&["PP", "40", "100", "12", "50.0"]);
    let pp = progress.prompt_progress();
    assert_eq!((pp.cache, pp.read, pp.total, pp.ms), (Some(30), Some(40), Some(100), Some(12.0)));
    progress.note_live("PL 70 100 30 50.0");
    let pp = progress.prompt_progress();
    assert_eq!((pp.cache, pp.read, pp.total, pp.ms), (Some(30), Some(70), Some(100), Some(30.0)));
    progress.note_read(&["PP", "100", "100", "40", "50.0"]);
    let pp = progress.prompt_progress();
    assert_eq!((pp.cache, pp.read, pp.total, pp.ms), (Some(30), Some(100), Some(100), Some(40.0)));
    // The engine-level shared figure (what /slots reads) follows the last line.
    assert_eq!(progress.progress, Some((100, 100)));
    progress.reset_read();
    assert_eq!(progress.prompt_progress(), ProgressState::default());
    // ... but reset_read leaves the engine-level figure: Python's thread-local clears tl.state only.
    assert_eq!(progress.progress, Some((100, 100)));
}

/// Mirrors `test_prompt_progress.py::test_another_thread_does_not_see_it` +
/// `test_resume_effective_cap.py::test_note_resume_keeps_legacy_two_field_and_parses_extended_fields`:
/// the legacy two-field RESUME reports only `cache`; the extended one reports the post-respell
/// prompt/cap, and `_parse_done` folds those into `last` as `effective_prompt`/`effective_cap`.
#[test]
fn a_resume_line_feeds_the_done_line_s_effective_cap_and_prompt() {
    let mut progress = PromptProgress::default();
    let mut run = RunState::default();
    // The legacy two-field RESUME: the reused count only, no effective cap/prompt.
    progress.reset_read();
    progress.note_resume("RESUME 120");
    let pp = progress.prompt_progress();
    assert_eq!((pp.cache, pp.prompt, pp.cap), (Some(120), None, None));
    run.parse_done("DONE 10 128 1.0 2.0 length 0 0 120", pp.cap, pp.prompt);
    assert_eq!(run.last.effective_cap, None);
    assert_eq!(run.last.effective_prompt, None);
    // The extended RESUME: reused plus the post-respell prompt and cap.
    progress.reset_read();
    progress.note_resume("RESUME 120 133 8051");
    let pp = progress.prompt_progress();
    assert_eq!((pp.cache, pp.prompt, pp.cap), (Some(120), Some(133), Some(8051)));
    run.parse_done("DONE 10 133 1.0 2.0 length 0 0 120", pp.cap, pp.prompt);
    assert_eq!(run.last.effective_cap, Some(8051));
    assert_eq!(run.last.effective_prompt, Some(133));
}

/// Mirrors `test_live_usage.py::test_live_progress_lines`: a PL line moves the shared
/// `progress` and records its speed as the prefill mean; a line that is not a progress line
/// changes nothing.
#[test]
fn a_live_line_moves_the_shared_progress_and_the_prefill_mean() {
    let mut progress = PromptProgress::default();
    progress.note_live("PL 1600 3838 3900 410.3");
    assert_eq!(progress.progress, Some((1600, 3838)));
    assert_eq!(progress.prefill_tok_s_mean, Some(410.3));
    // "PL garbage": fewer than five fields, so nothing is recorded.
    progress.note_live("PL garbage");
    assert_eq!(progress.progress, Some((1600, 3838)));
    assert_eq!(progress.prefill_tok_s_mean, Some(410.3));
}

/// A PP/PL line whose time field is absent or unparseable leaves any earlier `ms` in place
/// (Python `_note_read`'s `try/except (IndexError, ValueError)`).
#[test]
fn a_read_line_without_a_time_keeps_an_earlier_time() {
    let mut progress = PromptProgress::default();
    progress.note_read(&["PP", "40", "100", "12"]);
    assert_eq!(progress.prompt_progress().ms, Some(12.0));
    // Field 3 absent (IndexError): the earlier ms stays.
    progress.note_read(&["PP", "50", "100"]);
    let pp = progress.prompt_progress();
    assert_eq!((pp.read, pp.total, pp.ms), (Some(50), Some(100), Some(12.0)));
    // Field 3 present but unparseable (ValueError): the earlier ms stays.
    progress.note_read(&["PP", "60", "100", "xyz"]);
    let pp = progress.prompt_progress();
    assert_eq!((pp.read, pp.total, pp.ms), (Some(60), Some(100), Some(12.0)));
}

/// Mirrors the batch handoff's `_set_resume_effective`: a committed sub-run updates the live
/// prompt/cap, and a `None` leaves the field in place.
#[test]
fn a_batch_handoff_updates_the_live_prompt_and_cap() {
    let mut progress = PromptProgress::default();
    progress.note_resume("RESUME 120");
    progress.set_resume_effective(Some(133), Some(8051));
    let pp = progress.prompt_progress();
    assert_eq!((pp.cache, pp.prompt, pp.cap), (Some(120), Some(133), Some(8051)));
    // Neither given: both fields stay.
    progress.set_resume_effective(None, None);
    let pp = progress.prompt_progress();
    assert_eq!((pp.cache, pp.prompt, pp.cap), (Some(120), Some(133), Some(8051)));
}
