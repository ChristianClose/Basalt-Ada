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
#[path = "../test/test_engine_stats.rs"]
mod tests;
