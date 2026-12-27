//! Per-request statistics accumulation — the bookkeeping half of `serve/engine/process_slots.py`
//! plus the `last`-dict model from `serve/engine/process.py`.
//!
//! Python keeps a request's running stats in a thread-local `last` dict (reset per request at
//! `process.py:934`), populated by `_parse_done` (the engine's `DONE` line) and merged by
//! `_bdone_last` (a slot's `BDONE` line), then folded across a request's runs by `_carry_drafts`,
//! `_note_first_reused` and `_carry_run`. `read_ms` / `net_read` accumulate the prompt-read time
//! a run defers to its `BDONE`. A slot's draft counts are tracked engine-level in `slot_drafts`
//! (`_note_bdone`).
//!
//! Python's `last is not last0` identity test (detecting whether a run rebound `last` to a fresh
//! dict) is modelled with a generation counter: `RunState.last_gen` increments every time `last` is
//! rebound (`parse_done` / `bdone_last`), and the caller snapshots that generation before the
//! request's runs. "Fresh" means the current generation differs from the snapshot. That is exactly
//! Python's rebind identity — a run that rebinds `last` to value-equal stats (e.g. a reset to `{}`)
//! still counts as fresh, which a value comparison would miss. The snapshot's *stats* are never
//! read, only the generation.
//!
//! TODO(p4-engine-slots): `RunState`/`SlotDrafts` are wired by `EngineBatch.generate_batched` and
//! `PromptProgress` by the EngineSolo/EngineBatch run loops (not yet ported); `#![allow(dead_code)]`
//! until then.

#![allow(dead_code)] // TODO(p4-engine-slots|p4-engine-run): wired by the EngineSolo/EngineBatch run loops

use std::collections::HashMap;

use crate::engine_slots::is_digit_word;

/// A slot's draft-prediction counts, from the slot's last `BDONE` (`process_slots.py::_note_bdone`).
/// `at` is the wall-clock time the `BDONE` was seen (Python's `time.time()`); callers supply it so
/// the module stays pure.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlotDrafts {
    pub accepted: Option<i64>,
    pub offered: Option<i64>,
    pub at: f64,
}

/// Record a slot's draft counts from its `BDONE` line: `BDONE <slot> <n> <fin> <ms> <acc> <off> ...`
/// (Python `_note_bdone`). The counts are `None` unless the engine sent them (fields 5 and 6).
pub fn note_bdone(
    slot_drafts: &mut HashMap<usize, SlotDrafts>,
    slot: usize,
    fields: &[&str],
    now: f64,
) {
    let known = fields.len() >= 7 && is_digit_word(fields[5]) && is_digit_word(fields[6]);
    slot_drafts.insert(
        slot,
        SlotDrafts {
            accepted: if known { fields[5].parse().ok() } else { None },
            offered: if known { fields[6].parse().ok() } else { None },
            at: now,
        },
    );
}

/// The per-request stats dict Python calls `last` (every field optional — the dict is empty until
/// a `DONE`/`BDONE` fills it). Field sources: `process.py::_parse_done` (the `DONE` line) and
/// `process_slots.py::_bdone_last` (a slot's `BDONE` line).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RunStats {
    pub generated: Option<i64>,
    pub prompt_tokens: Option<i64>,
    pub prompt_ms: Option<f64>,
    pub decode_ms: Option<f64>,
    pub finish: Option<String>,
    /// The engine's effective prompt budget / prompt length, from the live progress state
    /// (`prompt_progress()`'s `cap`/`prompt`); set only when non-zero.
    pub effective_cap: Option<i64>,
    pub effective_prompt: Option<i64>,
    pub drafts_accepted: Option<i64>,
    pub drafts_offered: Option<i64>,
    pub reused: Option<i64>,
    pub hits: Option<i64>,
    pub lookups: Option<i64>,
    pub file_reads: Option<i64>,
    pub prompt_read: Option<i64>,
    pub offloaded: Option<i64>,
    pub windows: Option<i64>,
    pub read_ms: Option<f64>,
    pub read_n: Option<i64>,
}

/// One request's accumulated statistics: the `last` dict plus the read-time accumulators.
/// Python keeps these thread-local per request; Rust models them as an explicit value the
/// caller snapshots (`last0`) before the request's runs.
#[derive(Clone, Debug, Default)]
pub struct RunState {
    pub last: RunStats,
    /// Prompt-read milliseconds accumulated across the request's runs (`self.read_ms`).
    pub read_ms: f64,
    /// `(ms, n)` prompt-read time/count summed over runs that report it (`self.net_read`).
    pub net_read: Option<(f64, i64)>,
    /// Incremented every time `last` is rebound (`parse_done` / `bdone_last`). The caller snapshots
    /// it before the request's runs; a differing generation means a fresh run rebound `last`
    /// (Python's `last is not last0`). Only the generation is compared, never the stats.
    pub last_gen: u64,
}

impl RunState {
    /// Parse the engine's `DONE` line into a fresh `last` dict (Python `_parse_done`, the stats
    /// half; the `REQUEST_LINES` echo is handler-side). Layout, indexed from 0:
    /// `DONE <gen> <ptok> <pms> <dms> <finish> <acc> <off> <reused> <hits> <lookups> _ <file_reads>
    /// _ <prompt_read> <offloaded> <windows> <read_ms>`. Fields 11 and 13 are not read.
    /// `effective_cap`/`effective_prompt` come from the live progress state and are recorded only
    /// when non-zero (Python's `if pp.get("cap"):` truthiness).
    pub fn parse_done(
        &mut self,
        line: &str,
        effective_cap: Option<i64>,
        effective_prompt: Option<i64>,
    ) {
        let fields: Vec<&str> = line.split_whitespace().collect();
        self.read_ms += fields.get(3).and_then(|v| v.parse().ok()).unwrap_or(0.0);

        let mut last = RunStats::default();
        last.generated = fields.get(1).and_then(|v| v.parse().ok());
        last.prompt_tokens = fields.get(2).and_then(|v| v.parse().ok());
        last.prompt_ms = fields.get(3).and_then(|v| v.parse().ok());
        last.decode_ms = fields.get(4).and_then(|v| v.parse().ok());
        last.finish = fields.get(5).map(|v| v.to_string());
        if effective_cap.unwrap_or(0) != 0 {
            last.effective_cap = effective_cap;
        }
        if effective_prompt.unwrap_or(0) != 0 {
            last.effective_prompt = effective_prompt;
        }
        if fields.len() >= 9 {
            last.drafts_accepted = fields.get(6).and_then(|v| v.parse().ok());
            last.drafts_offered = fields.get(7).and_then(|v| v.parse().ok());
            last.reused = fields.get(8).and_then(|v| v.parse().ok());
        }
        if fields.len() >= 11 {
            last.hits = fields.get(9).and_then(|v| v.parse().ok());
            last.lookups = fields.get(10).and_then(|v| v.parse().ok());
        }
        if fields.len() >= 13 {
            last.file_reads = fields.get(12).and_then(|v| v.parse().ok());
        }
        if fields.len() >= 15 {
            last.prompt_read = fields.get(14).and_then(|v| v.parse().ok());
        }
        if fields.len() >= 16 {
            last.offloaded = fields.get(15).and_then(|v| v.parse().ok());
        }
        if fields.len() >= 17 {
            last.windows = fields.get(16).and_then(|v| v.parse().ok());
        }
        if fields.len() >= 18 {
            let read_ms = fields.get(17).and_then(|v| v.parse().ok()).unwrap_or(0.0);
            let read_n = last.prompt_read.unwrap_or(0);
            last.read_ms = Some(read_ms);
            last.read_n = Some(read_n);
            let (prior_ms, prior_n) = self.net_read.unwrap_or((0.0, 0));
            self.net_read = Some((prior_ms + read_ms, prior_n + read_n));
        }
        self.last = last; // rebind `last` to a fresh dict (Python `self.last = {...}`)
        self.last_gen += 1;
    }

    /// Merge a slot's `BDONE` line into `last` (Python `_bdone_last`). The seven count keys
    /// (drafts/windows/hits/lookups/offloaded/file_reads) are RESET per run — `None` when this
    /// `BDONE` omits them — so an older engine never inherits an earlier run's counts. Everything
    /// else (prompt_tokens, prompt_ms, reused, effective_*, prompt_read, read_ms, read_n) is kept.
    /// A deferred prompt-read ms (field 12) adds to the request's `read_ms`.
    pub fn bdone_last(&mut self, fields: &[&str]) {
        if fields.len() < 5 {
            return; // Python: `len(f) < 5 or not isinstance(self.last, dict)` — last is always a dict.
        }
        if fields.len() >= 13 {
            let pend_ms: f64 = fields[12].parse().unwrap_or(0.0);
            if pend_ms > 0.0 {
                self.read_ms += pend_ms;
            }
        }
        let last = &mut self.last;
        let old_generated = last.generated;

        let (drafts_accepted, drafts_offered) =
            if fields.len() >= 7 && is_digit_word(fields[5]) && is_digit_word(fields[6]) {
                (fields[5].parse().ok(), fields[6].parse().ok())
            } else {
                (None, None)
            };
        let windows =
            if fields.len() >= 8 && is_digit_word(fields[7]) { fields[7].parse().ok() } else { None };
        let (hits, lookups, offloaded) = if fields.len() >= 11
            && (8..=10).all(|i| is_digit_word(fields[i]))
        {
            (fields[8].parse().ok(), fields[9].parse().ok(), fields[10].parse().ok())
        } else {
            (None, None, None)
        };
        let file_reads =
            if fields.len() >= 12 && is_digit_word(fields[11]) { fields[11].parse().ok() } else { None };

        last.drafts_accepted = drafts_accepted;
        last.drafts_offered = drafts_offered;
        last.windows = windows;
        last.hits = hits;
        last.lookups = lookups;
        last.offloaded = offloaded;
        last.file_reads = file_reads;
        last.finish = Some(fields[3].to_string());
        last.decode_ms = fields[4].parse().ok();
        last.generated =
            if is_digit_word(fields[2]) { fields[2].parse().ok() } else { old_generated };
        self.last_gen += 1; // rebind `last` (Python `self.last = {**prev, **counts, ...}`)
    }

    /// Carry a run's draft/window counts across the request's runs (Python `_carry_drafts`).
    /// Mid-request the counts accumulate in `carry`; at the request's last run they are folded into
    /// `last` (only when that run reported the counts) and `carry` resets.
    pub fn carry_drafts(&mut self, carry: &mut [i64; 3], is_final: bool) {
        let has_drafts =
            self.last.drafts_offered.is_some() && self.last.drafts_accepted.is_some();
        let has_windows = self.last.windows.is_some();
        if is_final {
            if has_drafts {
                if let Some(acc) = self.last.drafts_accepted.as_mut() {
                    *acc += carry[0];
                }
                if let Some(off) = self.last.drafts_offered.as_mut() {
                    *off += carry[1];
                }
            }
            if has_windows {
                if let Some(w) = self.last.windows.as_mut() {
                    *w += carry[2];
                }
            }
            *carry = [0, 0, 0];
        } else {
            if has_drafts {
                carry[0] += self.last.drafts_accepted.unwrap_or(0);
                carry[1] += self.last.drafts_offered.unwrap_or(0);
            }
            if has_windows {
                carry[2] += self.last.windows.unwrap_or(0);
            }
        }
    }

    /// Record the FIRST run's `reused` count for the request (Python `_note_first_reused`). A run
    /// is fresh when `last`'s generation differs from the pre-request snapshot; the first fresh
    /// run's `reused` is kept in `first` so the request's last run can report it instead of losing it.
    pub fn note_first_reused(&self, first: &mut Vec<i64>, last0_gen: u64) {
        if !first.is_empty() {
            return; // already recorded the first run's reuse
        }
        if self.last_gen == last0_gen {
            return; // `last is last0`: no fresh run has rebound it yet
        }
        if let Some(reused) = self.last.reused {
            first.push(reused);
        }
    }

    /// Fold a run's carried counts into the request's stats (Python `_carry_run`). At the request's
    /// last run: report the carried `reused`, the accumulated prompt-read time (`read_ms`) as
    /// `prompt_ms`, and the summed `net_read`. Always carries drafts.
    pub fn carry_run(
        &mut self,
        carry: &mut [i64; 3],
        first: &mut Vec<i64>,
        last0_gen: u64,
        is_final: bool,
    ) {
        self.note_first_reused(first, last0_gen);
        if is_final && self.last_gen != last0_gen {
            if let Some(reused) = first.first().copied() {
                self.last.reused = Some(reused);
            }
            if self.read_ms > 0.0 {
                self.last.prompt_ms = Some(self.read_ms);
            }
            if let Some((ms, n)) = self.net_read {
                self.last.read_ms = Some(ms);
                self.last.read_n = Some(n);
            }
            first.clear();
        }
        self.carry_drafts(carry, is_final);
    }
}

/// The prompt-read progress dict Python keeps thread-local as `tl.state`
/// (`process.py::prompt_progress`): `read`/`total`/`ms` from a request's PP/PL lines and
/// `cache`/`prompt`/`cap` from its RESUME line. Every field is optional — the dict is empty until a
/// progress line fills it. `_parse_done` reads `cap`/`prompt` from here for `last`'s
/// `effective_cap`/`effective_prompt`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ProgressState {
    pub read: Option<i64>,
    pub total: Option<i64>,
    pub ms: Option<f64>,
    pub cache: Option<i64>,
    pub prompt: Option<i64>,
    pub cap: Option<i64>,
}

/// The prompt-read state of one engine launch: the engine-level `progress` (the last PP/PL line of
/// ANY request — the shared figure `/slots` and the monitor read), the engine-level
/// `prefill_tok_s_mean`, and this thread's `tl.state`. Python splits these across the engine
/// (`self.progress`, `self.prefill_tok_s_mean`) and a thread-local (`self._tl.state`); they are kept
/// together here because one request's run loop is the only writer of all three. Mirrors
/// `process.py::_note_read`/`_note_resume`/`_reset_read`/`prompt_progress`/`_set_resume_effective`
/// and `process_slots.py::_note_live`.
#[derive(Clone, Debug, Default)]
pub struct PromptProgress {
    /// The engine-level `self.progress`: `(read, total)` of the last PP/PL line of any request.
    pub progress: Option<(i64, i64)>,
    /// The engine-level `self.prefill_tok_s_mean`: a PL line's instantaneous tok/s.
    pub prefill_tok_s_mean: Option<f64>,
    /// This thread's `tl.state`; `None` until a PP/PL/RESUME line fills it (Python's thread-local).
    state: Option<ProgressState>,
}

impl PromptProgress {
    /// Record a PP/PL line's already-split fields (Python `_note_read`): the engine-level
    /// `progress` and this thread's `read`/`total`/`ms`, MERGED into any existing `tl.state` (a
    /// request's RESUME `cache` survives a later PP line). `ms` is recorded only when field 3 is a
    /// float; an absent or unparseable one leaves any earlier `ms` in place (Python's
    /// `try/except (IndexError, ValueError)`).
    pub fn note_read(&mut self, fields: &[&str]) {
        let read = fields.get(1).and_then(|word| word.parse::<i64>().ok());
        let total = fields.get(2).and_then(|word| word.parse::<i64>().ok());
        let (Some(read), Some(total)) = (read, total) else {
            // Python's int(f[1])/int(f[2]) would raise; every caller guards with isdigit first.
            return;
        };
        self.progress = Some((read, total));
        let state = self.state.get_or_insert_with(ProgressState::default);
        state.read = Some(read);
        state.total = Some(total);
        if let Some(ms) = fields.get(3).and_then(|word| word.parse::<f64>().ok()) {
            state.ms = Some(ms);
        }
    }

    /// Record a `PL <position> <total> <ms> <tok/s>` line (Python `_note_live`): the read as
    /// `_note_read`, and the line's instantaneous speed as the engine's prefill mean. A line that is
    /// not a progress line (fewer than five fields, or a non-digit count) changes nothing.
    pub fn note_live(&mut self, line: &str) {
        let live = match crate::engine_batch::parse_live_line(line) {
            Some(live) => live,
            None => return,
        };
        let fields: Vec<&str> = line.split_whitespace().collect();
        self.note_read(&fields);
        if let Some(tok_s) = live.tok_s {
            self.prefill_tok_s_mean = Some(tok_s);
        }
    }

    /// Record a `RESUME <reused> [<prompt> <cap>]` line (Python `_note_resume`): the reused count,
    /// and — only when the line carries both and both are positive — the post-respell effective
    /// prompt length and cap.
    pub fn note_resume(&mut self, line: &str) {
        let facts = match crate::engine_batch::parse_resume_line(line) {
            Some(facts) => facts,
            None => return,
        };
        let state = self.state.get_or_insert_with(ProgressState::default);
        state.cache = Some(facts.cache);
        if let Some(prompt) = facts.prompt {
            state.prompt = Some(prompt);
        }
        if let Some(cap) = facts.cap {
            state.cap = Some(cap);
        }
    }

    /// Update this thread's live prompt/cap in logical pass coordinates after a batch sub-run
    /// commits (Python `_set_resume_effective`).
    pub fn set_resume_effective(&mut self, eff_prompt: Option<i64>, eff_cap: Option<i64>) {
        let state = self.state.get_or_insert_with(ProgressState::default);
        if let Some(prompt) = eff_prompt {
            state.prompt = Some(prompt);
        }
        if let Some(cap) = eff_cap {
            state.cap = Some(cap);
        }
    }

    /// Forget this thread's progress (Python `_reset_read`), starting a request's run. The
    /// engine-level `progress` and `prefill_tok_s_mean` are reset by the request itself.
    pub fn reset_read(&mut self) {
        self.state = None;
    }

    /// A copy of this thread's progress dict (Python `prompt_progress`); empty when no progress line
    /// has filled it. `_parse_done` reads `cap`/`prompt` from it for `effective_cap`/`effective_prompt`.
    pub fn prompt_progress(&self) -> ProgressState {
        self.state.clone().unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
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
}