//! The resident `basalt --serve` engine process and its line protocol.
//!
//! The full protocol is documented in `serve/engine/process.py`. This module covers both halves:
//!
//! * **Start-up** — spawn the engine, collect its `INFO k=v` facts, wait for `READY <ctx> [stop]`.
//! * **Per-request** — write a `GENT` line to the engine's stdin and read the `T`/`PT`/`PP`/`RESUME`/
//!   `DONE`/`ERR` lines it answers with (see [`Engine::generate`]).
//!
//! A background task owns the engine's stdout for the whole lifetime of the process so the pipe never
//! fills and the engine never blocks on a write; post-READY lines are delivered to whichever request is
//! in flight through a channel the request holds the engine's lock over.
//!
//! # The GENT wire format
//!
//! ```text
//! GENT <max_new><sampling keys><clip> <nbytes><header words>\n<body>
//! ```
//!
//! where *sampling keys* are the ` k=v` words from [`sampling_keys`], *clip* is ` clip=1` when the text
//! is allowed to clip to the remaining context room, *nbytes* is the UTF-8 byte length of *body*, and
//! *header words* are the ` plain=`/` cut=` spans from [`build_gent_payload`]. The engine tokenizes
//! *body* itself; `plain`/`cut` tell it which byte spans are verbatim client text (so control tokens it
//! injects are not re-tokenized as data) and where tokenization may resume across them.

use std::collections::{BTreeMap, HashMap};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use serde_json::{Map, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::{mpsc, Mutex};

use crate::engine_control::{
    classify_encode_line, encode_images_command, encode_video_command, monotonic_secs, EncodeLine,
    EncodeOutcome, QueueEmpty, ENC_TIMEOUT_S, ENC_WAIT_FLOOR_S,
};
use crate::engine_lines::engine_line;
use crate::engine_run::{route, EngineProc, EngineRun, QueueItem, Route};
use crate::engine_slots::SlotState;
use crate::engine_solo::{
    generate_once, SoloEngine, SoloFlow, SoloRequest, SoloFailure, SoloYield,
};
use crate::engine_batch::{generate_batched, BatchCtx, BatchRequest, Ctl};
use crate::engine_console::ConsoleLines;
use crate::engine_stats::{ProgressState, PromptProgress, RunState, SlotDrafts};
use crate::errors::{ControlFailure, ServerFailure};
use crate::grammar::{GPROMPT_KEY, REQUEST_KEY as GRAMMAR_KEY};
use crate::logit_bias::REQUEST_KEY as BIAS_KEY;
use crate::logprobs::REQUEST_KEY as LOGPROBS_KEY;
use crate::service_core::{EngineFacts, EnginePass, PassPrompt};
use crate::suspend;
use crate::vision::VisionEngine;
use crate::vram;

/// How long to wait for the engine's READY line. A cold model load is not a hang, so this is generous; it
/// mirrors `ENGINE_READY_S` in `serve/engine/process.py`.
const READY_TIMEOUT: Duration = Duration::from_secs(900);

/// How long the engine gets to end after a QUIT before it is left to be reaped. Mirrors `QUIT_S`.
const QUIT_TIMEOUT: Duration = Duration::from_secs(20);

/// How long `_abort_start` gives a child that never came up to exit (the `proc.wait(timeout=5)`
/// of `process.py:460`).
const ABORT_START_TIMEOUT: Duration = Duration::from_secs(5);

/// How long `restart` waits for a failed start's child to exit before blaming a still-releasing
/// engine (the `proc.wait(timeout=60)` of `process.py:683`).
const EXIT_WAIT_TIMEOUT: Duration = Duration::from_secs(60);

/// How long `exit_code` waits for an engine that is still running (the `proc.wait(timeout=5)` of
/// `process.py:624`): a child that outlives it reads `None`, as Python's does.
const EXIT_CODE_TIMEOUT: Duration = Duration::from_secs(5);

/// Python's `RESTART_RETRY_S` (`process.py:658`): the seconds between `restart()` tries, for the
/// GPU/RAM the dead engine holds to be released. The engine carries it as a field so a test can
/// shorten it, exactly as Python's lifecycle tests patch the class attribute.
const RESTART_RETRY_S: f64 = 15.0;

/// Python's `restart(tries=3)` default (`process.py:660`): the start-up attempts a restart makes
/// when the caller states none.
const RESTART_TRIES: i64 = 3;

/// Prefix the engine prints on its informational fact lines.
const INFO_PREFIX: &str = "INFO ";
/// The line that ends start-up and carries the context size.
const READY_KEYWORD: &str = "READY";
/// Prefix of the line reporting whether the in-engine encoder reads video.
const VIDEO_PREFIX: &str = "VIDEO ";
/// The token that marks an engine as honouring STOP mid-request.
const STOP_TOKEN: &str = "stop";
/// The command that asks the engine to end.
const QUIT_COMMAND: &str = "QUIT\n";
/// The command that asks the engine to end the request in flight.
#[allow(dead_code)] // old direct-engine path, replaced by the prepare/run seams; regression tests still exercise it.
const STOP_COMMAND: &str = "STOP\n";

/// The silence allowance, seconds: how long a request waits for the engine's next line before the
/// server ends a silent engine. Mirrors `ENGINE_SILENCE_S` in `serve/engine/process.py` (300.0); `0.0`
/// waits forever, so a real allowance keeps a wedged engine from holding a request open indefinitely.
const ENGINE_SILENCE_S: f64 = 300.0;

/// How many parsed lines the engine's stdout task may queue ahead of the reader.
const ENGINE_LINE_CHANNEL_CAPACITY: usize = 64;

/// The penalty window reported for a request that sets a penalty but no `penalty_last_n`. Mirrors
/// `PENALTY_LAST_N_DEFAULT` in `serve/engine/process.py` (llama.cpp's default).
const PENALTY_LAST_N_DEFAULT: i64 = 64;

/// Prefix of a token line (`T <id>`).
#[allow(dead_code)] // old direct-engine path, replaced by the prepare/run seams; regression tests still exercise it.
const TOKEN_PREFIX: &str = "T ";
/// The keyword that ends a generation successfully (`DONE ...`).
const DONE_KEYWORD: &str = "DONE";
/// The keyword that ends a generation with an error (`ERR ...`).
const ERR_KEYWORD: &str = "ERR";

// ---------------------------------------------------------------------------
// Start-up line classification
// ---------------------------------------------------------------------------

/// A parsed engine stdout line. Only the start-up variants are interpreted here; anything else is kept
/// verbatim for the request protocol to classify later.
#[derive(Debug, PartialEq, Eq)]
pub enum EngineLine {
    Info(Vec<(String, String)>),
    Ready { context: u64, can_stop: bool },
    Video(String),
    Other(String),
    /// The engine's output closed (it exited, or the pipe broke).
    Eof,
}

/// Classify one engine stdout line.
fn parse_line(line: &str) -> EngineLine {
    if let Some(rest) = line.strip_prefix(INFO_PREFIX) {
        let facts = rest
            .split_whitespace()
            .filter_map(|pair| pair.split_once('='))
            .map(|(key, value)| (key.to_string(), value.to_string()))
            .collect();
        return EngineLine::Info(facts);
    }
    if line == READY_KEYWORD || line.starts_with(&format!("{READY_KEYWORD} ")) {
        let mut fields = line.split_whitespace();
        fields.next(); // the READY keyword
        let context = fields.next().and_then(|s| s.parse().ok()).unwrap_or(0);
        let can_stop = fields.any(|field| field == STOP_TOKEN);
        return EngineLine::Ready { context, can_stop };
    }
    if let Some(rest) = line.strip_prefix(VIDEO_PREFIX) {
        return EngineLine::Video(rest.trim().to_string());
    }
    EngineLine::Other(line.to_string())
}

/// Consume start-up lines until READY, returning `(context, can_stop, info facts)`.
///
/// Split out from `start` so the handshake is testable by feeding a channel, without spawning a process.
pub async fn wait_for_ready(
    receiver: &mut mpsc::Receiver<EngineLine>,
) -> Result<(u64, bool, HashMap<String, String>), String> {
    let deadline = tokio::time::Instant::now() + READY_TIMEOUT;
    let mut info = HashMap::new();
    loop {
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        let next = match tokio::time::timeout(remaining, receiver.recv()).await {
            Ok(Some(line)) => line,
            Ok(None) => return Err("the engine's output channel closed before READY".to_string()),
            Err(_) => {
                return Err(format!(
                    "the engine did not report READY within {} s",
                    READY_TIMEOUT.as_secs()
                ))
            }
        };
        match next {
            EngineLine::Info(facts) => {
                for (key, value) in facts {
                    info.insert(key, value);
                }
            }
            EngineLine::Video(state) => {
                info.insert("video".to_string(), state);
            }
            EngineLine::Ready { context, can_stop } => {
                if context == 0 {
                    return Err("the engine reported an invalid READY (context 0)".to_string());
                }
                return Ok((context, can_stop, info));
            }
            EngineLine::Other(_) => {}
            EngineLine::Eof => return Err("the engine exited before it was ready".to_string()),
        }
    }
}

// ---------------------------------------------------------------------------
// GENT request construction (pure functions)
// ---------------------------------------------------------------------------

/// The sampling parameters of a single request, as the OpenAI/Anthropic APIs express them. A field left
/// as `None` is not sent to the engine, which then applies its own default — mirroring how
/// `ProcessEngine.sampling_keys` in `serve/engine/process.py` omits absent keys.
///
/// The remaining server-internal keys (`_clip`, `_reply`, `_gprompt`, grammar, bias, logprobs) are set
/// by the server, not the client. Clip is the separate word on the GENT line; the structured-output
/// keys below are the ones the request's tools and response format resolve to. The projection, reply
/// and script-filter keys follow with the work that owns them.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Sampling {
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub top_k: Option<i64>,
    pub min_p: Option<f64>,
    pub repetition_penalty: Option<f64>,
    pub frequency_penalty: Option<f64>,
    pub presence_penalty: Option<f64>,
    pub penalty_last_n: Option<i64>,
    pub thinking_temperature: Option<f64>,
    pub think_close: Option<i64>,
    pub think_close_seq: Option<i64>,
    pub seed: Option<i64>,
    pub tfs: Option<f64>,
    pub typical: Option<f64>,
    pub top_a: Option<f64>,
    pub xtc_probability: Option<f64>,
    pub xtc_threshold: Option<f64>,
    pub dynatemp_min: Option<f64>,
    pub dynatemp_max: Option<f64>,
    pub dynatemp_exponent: Option<f64>,
    pub smoothing_factor: Option<f64>,
    pub smoothing_curve: Option<f64>,
    /// The request's grammar spec (the `_grammar` key of `serve/api/grammar.py`): what the engine
    /// builds its constraint from. `None` sends no grammar.
    pub grammar: Option<Value>,
    /// The token count of the original prompt when generated or forced tokens already follow it (the
    /// `_gprompt` key of `serve/api/grammar.py`): the engine enforces the grammar from that token on.
    /// Sent only when a grammar is sent.
    pub gprompt: Option<i64>,
    /// The request's checked logit-bias map (the `_logit_bias` key of `serve/api/logit_bias.py`).
    pub logit_bias: Option<BTreeMap<i64, f64>>,
    /// The request's checked count of alternatives (the `_logprobs` key of `serve/api/logprobs.py`):
    /// the engine sends a `P` line per pick when it is set. `None` sends no key.
    pub logprobs: Option<i64>,
}

/// Format a float the way Python's `repr` does, so the value the engine receives is byte-identical to the
/// value the Python server would have sent.
///
/// Python's `repr` always shows a fractional part or exponent (`1.0`, never `1`), and uses the shortest
/// representation that round-trips. Rust's `{}` already produces the shortest round-trip form, so the only
/// correction needed is appending `.0` to a whole number. (Values outside roughly `1e-4 .. 1e16` would
/// also need scientific notation to match `repr` exactly; sampling parameters live well inside that range.)
pub fn py_float_repr(value: f64) -> String {
    if value.is_nan() {
        return "nan".to_string();
    }
    if value.is_infinite() {
        return if value > 0.0 { "inf".to_string() } else { "-inf".to_string() };
    }
    let shortest = format!("{value}");
    if shortest.contains('.') || shortest.contains('e') || shortest.contains('E') {
        shortest
    } else {
        format!("{shortest}.0")
    }
}

/// Build the ` k=v` sampling words for a GEN/GENT line, each value formatted as the Python server would
/// send it. A field left as `None` (or one that changes nothing — a repetition penalty of 1, a frequency
/// or presence penalty of 0) is omitted, so the engine applies its own default. Mirrors
/// `ProcessEngine.sampling_keys` in `serve/engine/process.py`.
///
/// The `Err` is the Python's `ValueError` when a key carries a line break or a NUL byte, which would
/// end the GENT header line early.
pub fn sampling_keys(sampling: &Sampling) -> Result<String, String> {
    let mut keys = String::new();

    if let Some(temperature) = sampling.temperature {
        // A temperature of 0 is greedy, the same as an absent one, so it is not sent.
        if temperature > 0.0 {
            keys.push_str(&format!(" temperature={}", py_float_repr(temperature)));
        }
    }
    if let Some(top_p) = sampling.top_p {
        keys.push_str(&format!(" top_p={}", py_float_repr(top_p)));
    }
    if let Some(top_k) = sampling.top_k {
        keys.push_str(&format!(" top_k={top_k}"));
    }
    if let Some(min_p) = sampling.min_p {
        keys.push_str(&format!(" min_p={}", py_float_repr(min_p)));
    }

    let repetition_on = sampling.repetition_penalty.map_or(false, |value| value != 1.0);
    let frequency_on = sampling.frequency_penalty.map_or(false, |value| value != 0.0);
    let presence_on = sampling.presence_penalty.map_or(false, |value| value != 0.0);
    if repetition_on {
        keys.push_str(&format!(
            " penalty_repeat={}",
            py_float_repr(sampling.repetition_penalty.unwrap())
        ));
    }
    if frequency_on {
        keys.push_str(&format!(
            " penalty_freq={}",
            py_float_repr(sampling.frequency_penalty.unwrap())
        ));
    }
    if presence_on {
        keys.push_str(&format!(
            " penalty_present={}",
            py_float_repr(sampling.presence_penalty.unwrap())
        ));
    }
    if repetition_on || frequency_on || presence_on {
        // The window the penalties count over: the request's, else llama.cpp's default.
        let last_n = sampling.penalty_last_n.unwrap_or(PENALTY_LAST_N_DEFAULT);
        keys.push_str(&format!(" penalty_last_n={last_n}"));
    }

    if let (Some(thinking_temperature), Some(think_close)) =
        (sampling.thinking_temperature, sampling.think_close)
    {
        if thinking_temperature >= 0.0 && think_close >= 0 {
            keys.push_str(&format!(
                " think_temp={} think_close={think_close}",
                py_float_repr(thinking_temperature)
            ));
            if let Some(think_close_seq) = sampling.think_close_seq {
                keys.push_str(&format!(" think_close_seq={think_close_seq}"));
            }
        }
    }

    if let Some(seed) = sampling.seed {
        keys.push_str(&format!(" seed={seed}"));
    }

    // The horde/koboldcpp filters and the dynamic temperature + smoothing.
    if let Some(tfs) = sampling.tfs {
        if tfs > 0.0 && tfs < 1.0 {
            keys.push_str(&format!(" tfs={}", py_float_repr(tfs)));
        }
    }
    if let Some(typical) = sampling.typical {
        if typical > 0.0 && typical < 1.0 {
            keys.push_str(&format!(" typ={}", py_float_repr(typical)));
        }
    }
    if let Some(top_a) = sampling.top_a {
        if top_a > 0.0 {
            keys.push_str(&format!(" top_a={}", py_float_repr(top_a)));
        }
    }
    if let Some(xtc_probability) = sampling.xtc_probability {
        if xtc_probability > 0.0 {
            keys.push_str(&format!(" xtc_p={}", py_float_repr(xtc_probability)));
            if let Some(xtc_threshold) = sampling.xtc_threshold {
                if xtc_threshold > 0.0 {
                    keys.push_str(&format!(" xtc_t={}", py_float_repr(xtc_threshold)));
                }
            }
        }
    }
    if let (Some(min), Some(max)) = (sampling.dynatemp_min, sampling.dynatemp_max) {
        if min != max {
            keys.push_str(&format!(
                " dyna_lo={} dyna_hi={}",
                py_float_repr(min),
                py_float_repr(max)
            ));
            if let Some(exponent) = sampling.dynatemp_exponent {
                if exponent > 0.0 {
                    keys.push_str(&format!(" dyna_exp={}", py_float_repr(exponent)));
                }
            }
        }
    }
    if let Some(smoothing_factor) = sampling.smoothing_factor {
        if smoothing_factor > 0.0 {
            keys.push_str(&format!(" sm_f={}", py_float_repr(smoothing_factor)));
            if let Some(smoothing_curve) = sampling.smoothing_curve {
                keys.push_str(&format!(" sm_c={}", py_float_repr(smoothing_curve)));
            }
        }
    }

    // The structured-output keys, in the order the Python appends them after the sampling words: the
    // token bias, then the grammar, then the gprompt — the gprompt only when a grammar is sent, because
    // it tells the engine where in the prompt the grammar starts. The logprobs key is last, as in the
    // Python; the projection, reply and script-filter keys slot in before it with the work that owns
    // them.
    let bias = crate::logit_bias::engine_key(sampling.logit_bias.as_ref());
    let gram = crate::grammar::engine_key(sampling.grammar.as_ref());
    let gp = if !gram.is_empty() {
        crate::grammar::gprompt_key(sampling.gprompt)
    } else {
        String::new()
    };
    let logprobs = crate::logprobs::engine_key(sampling.logprobs);
    let out = format!("{keys}{bias}{gram}{gp}{logprobs}");

    // A line break or a NUL byte would end the GENT header line early.
    check_keys_on_one_line(&out)?;
    Ok(out)
}

/// The Python's guard at the end of `ProcessEngine.sampling_keys`: a key carrying a line break or a
/// NUL byte would end the GENT header line early, so the whole word is refused. No current key can
/// produce one (the grammar JSON escapes its control characters), so this is a guard for the keys that
/// come later — tested directly rather than through an unreachable path.
fn check_keys_on_one_line(out: &str) -> Result<(), String> {
    if out.contains('\r') || out.contains('\n') || out.contains('\0') {
        return Err("engine sampling keys must not contain line breaks or NUL bytes".to_string());
    }
    Ok(())
}

/// Build the complete GENT payload for a text-generation request.
///
/// `plain` and `cuts` are the byte spans/offsets from [`crate::qwen4::render_spans`]; they are already in
/// UTF-8 byte offsets (Rust `String` indices), which is exactly what the `plain=`/`cut=` header words need.
/// `clip` is whether the text may clip to the remaining context room (`text.clip` in the Python server).
pub fn build_gent_payload(
    max_new: u32,
    sampling: &Sampling,
    body: &str,
    plain: &[(usize, usize)],
    cuts: &[usize],
    clip: bool,
) -> Result<String, String> {
    let nbytes = body.len(); // UTF-8 byte length, matching `len(body.encode("utf-8"))`
    let clip_word = if clip { " clip=1" } else { "" };

    let mut header_words = String::new();
    if !plain.is_empty() {
        let spans: Vec<String> = plain
            .iter()
            .map(|(start, end)| format!("{start}:{end}"))
            .collect();
        header_words.push_str(&format!(" plain={}", spans.join(",")));
    }
    if !cuts.is_empty() {
        let cut_words: Vec<String> = cuts.iter().map(|cut| cut.to_string()).collect();
        header_words.push_str(&format!(" cut={}", cut_words.join(",")));
    }

    let keys = sampling_keys(sampling)?;
    Ok(format!(
        "GENT {max_new}{keys}{clip_word} {nbytes}{header_words}\n{body}"
    ))
}

/// Build the `GEN`/`GENI` payload for an ids-generation request — the non-text branch of
/// `process_solo.py::_generate_once`. A plain `GEN` carries the prompt's token ids; a `GENI` adds the
/// request's embeddings handle between the sampling keys and the ids. `embeddings` is that handle
/// stringified exactly as Python's f-string would stringify it (`str(embeddings)`); `None` is Python's
/// falsy `embeddings`, which sends a plain `GEN`. Each id goes out as `int(t)` — token ids are whole,
/// so an `i64` formats byte-identically to Python's `str(int(t))`.
pub fn build_ids_payload(
    max_new: u32,
    sampling: &Sampling,
    ids: &[i64],
    embeddings: Option<&str>,
) -> Result<String, String> {
    let keys = sampling_keys(sampling)?;
    let ids_csv: Vec<String> = ids.iter().map(|token| token.to_string()).collect();
    let ids_csv = ids_csv.join(",");
    let payload = match embeddings {
        Some(embeddings) => format!("GENI {max_new}{keys} {embeddings} {ids_csv}\n"),
        None => format!("GEN {max_new}{keys} {ids_csv}\n"),
    };
    Ok(payload)
}

// ---------------------------------------------------------------------------
// Engine response parsing (pure functions)
// ---------------------------------------------------------------------------

/// What the engine reported on a `DONE` line. Mirrors the fields `ProcessEngine` reads out of the DONE
/// line in `serve/engine/process.py` (the generation count, the prompt token count, and the two timings);
/// `finish` is the engine's own stop reason, mapped to an OpenAI `finish_reason` by [`finish_reason`].
#[allow(dead_code)] // old direct-engine path, replaced by the prepare/run seams; regression tests still exercise it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DoneInfo {
    pub generated: u32,
    pub prompt_tokens: u32,
    pub prompt_ms: f64,
    pub decode_ms: f64,
    pub finish: String,
}

/// Parse a `DONE` line: `DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <finish> ...`.
///
/// The trailing fields (draft acceptances, cache hits, file reads, offload and window figures) are
/// monitoring-only and are not parsed here. A missing or unparseable field reads as zero/empty rather than
/// failing the request, matching the defensive indexing in `_parse_done`.
#[allow(dead_code)] // old direct-engine path, replaced by the prepare/run seams; regression tests still exercise it.
pub fn parse_done(line: &str) -> DoneInfo {
    let fields: Vec<&str> = line.split_whitespace().collect();
    let number_at = |index: usize| -> Option<f64> { fields.get(index)?.parse().ok() };
    DoneInfo {
        generated: number_at(1).unwrap_or(0.0) as u32,
        prompt_tokens: number_at(2).unwrap_or(0.0) as u32,
        prompt_ms: number_at(3).unwrap_or(0.0),
        decode_ms: number_at(4).unwrap_or(0.0),
        finish: fields.get(5).copied().unwrap_or("").to_string(),
    }
}

/// Map the engine's stop reason to an OpenAI `finish_reason`. Mirrors `finish_reason` in
/// `serve/api/openai.py`: only a token-cap/context-room stop reads `"length"`; everything else (a stop, a
/// cancel, an engine error, a client that left) reads `"stop"`, the only other word OpenAI has.
pub fn finish_reason(finish: &str) -> &'static str {
    if finish == "length" {
        "length"
    } else {
        "stop"
    }
}

/// An event produced while the engine answers a GENT request. The handler consumes these: a blocking
/// handler collects [`GenEvent::Token`]s until [`GenEvent::Done`]; a streaming handler forwards each token
/// as it arrives.
#[allow(dead_code)] // old direct-engine path, replaced by the prepare/run seams; regression tests still exercise it.
#[derive(Debug)]
pub enum GenEvent {
    /// One generated token id, in order.
    Token(u32),
    /// The generation finished; carries the engine's DONE figures.
    Done(DoneInfo),
    /// The generation failed; carries the engine's error text (or why the pipe broke).
    Err(String),
}

// ---------------------------------------------------------------------------
// The engine process
// ---------------------------------------------------------------------------

/// The run figures the generate bridge persists when a run ends — Python's engine-level `last`,
/// `progress` and `prefill_tok_s_mean` plus its thread-local `tl.state`, which this engine-level
/// seam reports as the latest run's. One lock: Python's GIL serialises these reads and writes for
/// free; here it is explicit.
#[derive(Debug, Default)]
pub(crate) struct RunFigures {
    /// Python's `self.last` (`process.py:337`): the most recent DONE's figures — the run's
    /// [`RunState`]; `None` until the first run completes (Python's `{}` reads as "no run yet").
    last: Option<RunState>,
    /// The durable rebind counter for `last`: Python rebinds `self.last` on every DONE, and the
    /// service's staleness check compares generations (`service_finish`'s `before_gen` against
    /// `fresh.last_gen`). Each completed run stamps the next generation onto what it persists.
    last_gen: u64,
    /// Python's `self.progress` (`process.py:343`): the engine-level `(read, total)` of the last
    /// PP/PL line of any request; `None` until a run has read a prompt.
    progress: Option<(i64, i64)>,
    /// Python's `self.prefill_tok_s_mean` (`process.py:342`): the engine-level prefill mean from
    /// the last PL line; `None` until a run has stated one.
    prefill_tok_s_mean: Option<f64>,
    /// Python's `tl.state` (`process.py:244`'s thread-local, exposed as `engine.prompt_progress()`):
    /// the latest run's prompt-read state. Python keeps it thread-local — the request thread's own
    /// read — so a read during a pass sees the previous pass's state until the pass completes; the
    /// engine-level seam reports the latest run's. Empty until a PP/PL/RESUME line fills it.
    prompt_state: ProgressState,
    /// Python's `tl.windows` (`process.py:203-213`): the batch windows of the engine run in
    /// progress, counted from its `BT` lines. The batched path counts them (`_count_window` on a
    /// `BT` line, `process_batch.py:461`) and resets them at a run's start (`_reset_windows`,
    /// `process_batch.py:29`) — that port lands with the batched path. A solo engine never
    /// counts: [`EngineFacts::window_stats`] then reads `(0, 0)`, the `getattr` default Python's
    /// own solo engine returns.
    windows: i64,
    /// Python's `tl.tokens` (`process.py:203-213`): the tokens those windows hold. Same story.
    tokens: i64,
}

impl RunFigures {
    /// Python's `EngineBatch._count_window` (`process_batch.py:461`): a `BT` line delivered
    /// `tokens` tokens — one more window of the batched run in progress, holding `tokens`.
    pub(crate) fn count_window(&mut self, tokens: i64) {
        self.windows += 1;
        self.tokens += tokens;
    }

    /// Python's `EngineBatch._reset_windows` (`process_batch.py:29`): a request's batched run
    /// starts, so the windows counted so far are no longer the run in progress'.
    pub(crate) fn reset_windows(&mut self) {
        self.windows = 0;
        self.tokens = 0;
    }

    /// Python's `self.progress = None` (`process_batch.py:27`): a batched request's start clears the
    /// engine-level progress figure, so a concurrent `/slots` read sees the new request's first PP/PL
    /// line and not the previous request's.
    pub(crate) fn reset_progress(&mut self) {
        self.progress = None;
    }
}

/// Python's `self.spawn` (`process.py:293`): the spawn configuration kept "to start it again" —
/// the engine's binary, its arguments and its working directory. `restart` re-launches from it.
#[derive(Clone)]
struct SpawnConfig {
    engine_bin: PathBuf,
    args: Vec<String>,
    cwd: Option<PathBuf>,
    /// Python's `child_env` (vision.py:919-927) for this engine: the environment overrides the
    /// child spawns with — a pool replica's CUDA view and RAM-table share token (server.py:770's
    /// replicas carry `gpu`/`ram_table_share` per card). `None` inherits the server's
    /// environment untouched, which is every non-pool engine's start.
    env: Option<BTreeMap<String, String>>,
    /// Python's `self.log_path` (`process.py:296`): the engine's log file path, `None` when the
    /// engine runs without one — its stderr then rides the log ring. The log file itself — the
    /// rotation, the stamped writer and the narrator that fills `load_status` — lands with that
    /// port; this engine keeps the path the way Python's constructor does.
    log: Option<PathBuf>,
}

/// A failed start during a restart, with Python's `EngineStartError`'s two halves: the reason, and
/// whether the program could not be started at all (Python's `self.proc is None` after `_launch`'s
/// `OSError`, `process.py:403` — `process.py:680`: a retry cannot help).
struct StartFailure {
    message: String,
    proc_none: bool,
}

/// A running engine process. Cloning is cheap (an `Arc` bump) and hands out another handle to the same
/// process, so request handlers can hold a stable reference without borrowing shared state across awaits.
///
/// The locks are deliberately separate: `request_lock` serializes generations, `stdin` is locked only for
/// the brief payload write so STOP/QUIT stay reachable mid-request, and `stdout_rx` is locked for the
/// duration of the request in flight (which already holds `request_lock`, so there is no contention).
#[derive(Clone)]
pub struct Engine {
    /// Serializes generation requests: the engine produces one completion at a time.
    request_lock: Arc<Mutex<()>>,
    /// The engine's stdin.
    stdin: Arc<Mutex<ChildStdin>>,
    /// The post-READY engine stdout lines, fed by the lifetime reader task.
    stdout_rx: Arc<Mutex<mpsc::Receiver<EngineLine>>>,
    /// The child process, for shutdown.
    child: Arc<Mutex<Child>>,
    /// The context size the engine reported at READY (Python's `self.max_context`,
    /// `process.py:365`): zeroed before every launch and stated by the new READY. Python's
    /// configured `--max-context` value (`process.py:334`) feeds `configured_ctx`, which the
    /// panel reads — that port lands with the panel's.
    max_context: Arc<AtomicU64>,
    /// Whether the engine honours STOP mid-request (Python's `self.can_stop`, `process.py:336`):
    /// False before every launch, stated by the new READY's `stop` word.
    can_stop: Arc<AtomicBool>,
    /// The engine's `INFO` facts (Python's `self.info`): emptied before every launch and gathered
    /// from the new start-up's INFO lines. A restart restores the preserved facts over it
    /// (`_restart`'s `setdefault` loop, `process.py:676`).
    info: Arc<std::sync::Mutex<HashMap<String, String>>>,
    /// Python's `self.known_ctx` (`process.py:467`): the context the engine stated when it last
    /// came up — it "survives a failed restart", so a restart that fails still reads the old
    /// context (the service's `again` check). Set at every activation, never reset by `_start`.
    known_ctx: Arc<AtomicU64>,
    /// Python's `self.spawn` (`process.py:293`): the spawn configuration kept to start the engine
    /// again — `restart` re-launches from it.
    spawn: Arc<SpawnConfig>,
    /// The server's log ring the engine's stderr feeds as `eng` (Python's `stderr_sink`, which
    /// server.py sets). A restart's child feeds the same ring.
    logs: Arc<crate::logbuf::LogBuffer>,
    /// Python's `self.load_status` (`process_run.py:29`): the running load's progress from the
    /// engine's log — the narrator fills it through `note_load` (`process_run.py:42`) while the
    /// weights load, and `_restart` resets it (`process.py:670`). This engine runs without a log
    /// file (its stderr rides the log ring), so the narrator never fills it and it reads the empty
    /// dict Python's `log=None` engine carries.
    load_status: Arc<std::sync::Mutex<Map<String, Value>>>,
    /// Python's `RESTART_RETRY_S` (`process.py:658`), as f64 bits: the seconds between `restart()`
    /// tries. A field so a test can shorten it, exactly as Python's lifecycle tests patch the
    /// class attribute.
    restart_retry_s: Arc<AtomicU64>,
    /// Python's `sleep_lock` (`process.py:300`): the lifecycle exchanges — sleep, wake, unload,
    /// close, discard — run one at a time. Python's lock is reentrant (discard takes it, then
    /// unload, then close); this port models that reentrancy with locked inner methods, so the
    /// lock itself is plain.
    sleep_lock: Arc<std::sync::Mutex<()>>,
    /// Python's `asleep` (`process_control.py:288`): the engine gave its VRAM back and is parked.
    asleep: Arc<AtomicBool>,
    /// Python's `parked` (`process_control.py:289`): the VRAM the driver moved out of each card at
    /// sleep ({gpu: MiB}), handed to wake's vram_check; None where NVML could not read it.
    parked: Arc<std::sync::Mutex<Option<HashMap<u32, u64>>>>,
    /// Python's `restore_s` (`process_control.py:301`): the seconds the driver's state restore
    /// took, as f64 bits.
    restore_s: Arc<AtomicU64>,
    /// Python's `silent_note` (`process_control.py:309`): why the engine last ended silently — the
    /// death note the service prints.
    silent_note: Arc<std::sync::Mutex<Option<String>>>,
    /// Python's `ended` (`process.py:452`): the engine is over — a retirement, a failed wake, a close.
    ended: Arc<AtomicBool>,
    /// Python's `unloaded` (`process.py:631`): the engine was explicitly unloaded, not crashed — the
    /// load path tells the two apart.
    unloaded: Arc<AtomicBool>,
    /// The run figures the generate bridge persists when a run ends (Python's engine-level
    /// `last`/`progress`/`prefill_tok_s_mean` and its thread-local `tl.state`).
    run_figs: Arc<std::sync::Mutex<RunFigures>>,
    /// Python's `self.gen` (`process.py:302`): the engine process's generation. Python increments it
    /// at every activation (`_activate`, `process.py:497`); this engine is constructed once its
    /// process is up, so it starts at 1, and a restart (the wider EngineControl port) would bump it.
    gen: Arc<AtomicU64>,
    /// Python's `engine._run.console` (`process_run.py:32`, reached through `_run_field("console")`,
    /// `process.py:172`): the console the slot table, the metrics and the Prometheus snapshot read
    /// their per-slot and per-expert figures from. Python keeps it on the engine's cached run, so it
    /// accumulates across requests; this engine's run is per-request, so the console lives here and
    /// the per-request reader feeds it (a line that arrives between requests waits in the stdout
    /// channel for the next request's reader, exactly as this engine's TRACE/CACHE lines do).
    console: Arc<ConsoleLines>,
    /// The engine's slot bookkeeping — Python's `EngineSlots` state (`slot_busy`, `slot_held`,
    /// `waiting`, `admission`, ...), a mixin on `ProcessEngine`, so it lives on the engine object;
    /// `_activate` rebuilds the per-slot arrays per generation (`process.py:476-491`).
    /// [`SlotState`] is the ported pure half: [`EngineFacts::queue_depth`] answers from it, and
    /// the batched path (a later slice) drives it against the engine's pipe.
    slots: Arc<std::sync::Mutex<SlotState>>,
    /// Python's `self.slot_cv` (`process_slots.py`): the condition variable the slot bookkeeping
    /// waits on — the batched path's control waits and slot releases block on it and notify it.
    slots_cv: Arc<Condvar>,
    /// Python's `self.ctl` (`process_slots.py`): the control-line semaphore — one request holds the
    /// engine's control lines at a time (`_take_control`/`_release_control`).
    ctl: Arc<Ctl>,
    /// Python's `self.prompt_lock` (`process_batch.py`): serialises holding a prompt on the engine.
    prompt_lock: Arc<std::sync::Mutex<()>>,
    /// Python's `self.slot_drafts` (`process_batch.py`): the per-slot draft counts, keyed by slot.
    slot_drafts: Arc<std::sync::Mutex<HashMap<usize, SlotDrafts>>>,
    /// The engine's shared batch run (Python's `self._run` on a batched engine): one persistent run
    /// with `batch` slot queues, created on the first batched request ([`Engine::batch_run`]) and
    /// fed by a lifetime reader for the engine's whole life. `None` on a solo engine, whose
    /// requests build a fresh run each.
    shared_run: Arc<std::sync::Mutex<Option<Arc<EngineRun>>>>,
    /// The server's tokio runtime, captured at [`start`]. Every engine seam that reaches the async
    /// child has to cross onto a runtime, and the threads that call them are not all runtime
    /// workers: the telemetry sampler's, the VRAM worker's and the park guard's are bare threads
    /// with no runtime context of their own. [`Engine::block_on_server`] is the one crossing; this
    /// handle is what lets it bridge from those threads instead of panicking on `Handle::current()`
    /// with "there is no reactor running". Python's engine methods cross nothing at all.
    rt: Arc<tokio::runtime::Handle>,
}

impl Engine {
    /// The context size the engine reported at READY (Python's `self.max_context`).
    pub fn max_context(&self) -> u64 {
        self.max_context.load(Ordering::SeqCst)
    }

    /// Whether the engine honours STOP mid-request (Python's `self.can_stop`).
    pub fn can_stop(&self) -> bool {
        self.can_stop.load(Ordering::SeqCst)
    }

    /// The engine's `INFO` facts (Python's `self.info`), as the handler's logit-bias check reads
    /// them; the service's reads go through [`EngineFacts::info`].
    pub fn info(&self) -> HashMap<String, String> {
        self.info.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// The engine's batch slots: the `batch_slots` INFO fact it reported at start-up (0 when it did
    /// not: one request at a time). Mirrors `ProcessEngine.batch`, which `serve/engine/process.py`
    /// sets from the same fact at start-up; the INFO facts arrive as strings, so this parses the one
    /// that is a slot count.
    pub fn batch(&self) -> usize {
        batch_from_info(&self.info.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// Whether the engine takes text prompts (Python's truthy `self.info.get("text_prompt")`, which
    /// the engine states as `INFO text_prompt=1`). An engine that does not state it takes ids only, and
    /// a text prompt resolves to ids before it is sent.
    fn takes_text_prompt(&self) -> bool {
        match self
            .info
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get("text_prompt")
        {
            Some(value) => match value.parse::<i64>() {
                Ok(count) => count != 0,
                // A non-numeric fact is Python's truthy non-empty string.
                Err(_) => !value.is_empty(),
            },
            None => false,
        }
    }

    /// Cross onto the server's runtime and block on `work`, from whichever kind of thread this is.
    ///
    /// The engine's child is tokio-async, so every seam that reaches it has to name a runtime, and
    /// the threads that call these seams are not all runtime workers: the telemetry sampler's, the
    /// VRAM worker's and the park guard's are bare threads with no runtime context of their own. A
    /// worker blocks in place, yielding itself so the lifetime reader and the per-request feeder
    /// keep driving the engine while the exchange waits; a bare thread enters the handle [`start`]
    /// captured in [`Engine::rt`] and blocks on it, instead of panicking on `Handle::current()`
    /// with "there is no reactor running". Python's engine methods cross nothing at all —
    /// `proc.poll()`, `proc.pid` — so this is the tokio crossing that stands in for both kinds of
    /// caller.
    ///
    /// The `work` receives the handle to block on; its return value must not borrow it. On a bare
    /// thread the handle's context is entered as well, so a `work` that reaches the async child
    /// through `Handle::current()` of its own accord — [`Engine::generate_blocking`] does — finds a
    /// runtime there instead of panicking.
    fn block_on_server<T>(&self, work: impl FnOnce(&tokio::runtime::Handle) -> T) -> T {
        match tokio::runtime::Handle::try_current() {
            Ok(_) => tokio::task::block_in_place(|| work(&tokio::runtime::Handle::current())),
            Err(_) => {
                let _entered = self.rt.enter();
                work(&self.rt)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The synchronous engine seam: the production `EngineFacts::generate` bridge
//
// `engine_solo::generate_once` is synchronous — it writes the prompt under `EngineRun`'s write lock
// and blocks on the run's line queues (Condvars) — while the resident `Engine` carries tokio-async
// pipes. The bridge reconciles the two the way the vision encoder's seam already does (`impl
// VisionEngine for Engine`): a synchronous adapter drives one `block_on` per pipe access on the
// runtime worker (or blocking thread) the service calls it from, and a task drains the lifetime
// reader's stdout channel into the run's queues — the role Python's reader thread plays
// (`process.py`'s `start_reader` filling `EngineRun`'s queues). The run is per request, so its
// queues never carry a previous request's lines.
// ---------------------------------------------------------------------------

/// The engine's stdin as a synchronous writer: [`EngineRun::write_stdin`] holds the run's write lock
/// and writes through this while the engine's pipe is tokio-async, so each write drives one `block_on`
/// around the async write and flush. The caller is a runtime worker or a blocking thread, as the
/// vision encoder's seam's is.
struct EngineStdin {
    stdin: Arc<Mutex<ChildStdin>>,
}

impl Write for EngineStdin {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        tokio::runtime::Handle::current().block_on(async {
            let mut stdin = self.stdin.lock().await;
            stdin.write_all(buf).await?;
            stdin.flush().await?;
            Ok(buf.len())
        })
    }

    fn flush(&mut self) -> io::Result<()> {
        // The write flushes; there is no separate buffer to drain.
        Ok(())
    }
}

/// The engine's child as an [`EngineProc`]: liveness and shutdown over the tokio child, each query
/// driving one `block_on`. Python's `EngineRun.proc` — `proc.poll()` for [`EngineProc::alive`],
/// `terminate`/`kill`/`wait` for the rest. `start_kill` ends the child; the engine honours QUIT/STOP
/// on its own protocol, so this is the server ending a wedged engine, not a normal stop.
struct EngineChildProc {
    child: Arc<Mutex<Child>>,
}

impl EngineProc for EngineChildProc {
    fn alive(&self) -> bool {
        tokio::runtime::Handle::current()
            .block_on(async { matches!(self.child.lock().await.try_wait(), Ok(None)) })
    }

    /// Ends the child without ever blocking: `start_kill` is itself non-blocking, so the only thing
    /// that could wait is the child lock. Unlike the sync-only queries around it, this is also
    /// called from async tasks (the stdout feeders end a wedged engine on a fatal verifier line),
    /// where `Handle::block_on` panics with "cannot start a runtime from within a runtime". If the
    /// lock is held (e.g. by a `wait`), the kill is handed to a task that takes it when it frees up.
    fn terminate(&self) {
        if let Ok(mut child) = self.child.try_lock() {
            let _ = child.start_kill();
            return;
        }
        let child = Arc::clone(&self.child);
        tokio::runtime::Handle::current().spawn(async move {
            let _ = child.lock().await.start_kill();
        });
    }

    fn kill(&self) {
        self.terminate();
    }

    fn wait(&self, timeout: Duration) -> bool {
        tokio::runtime::Handle::current().block_on(async {
            let mut child = self.child.lock().await;
            matches!(tokio::time::timeout(timeout, child.wait()).await, Ok(Ok(_)))
        })
    }
}

/// Render a pass's sampling keys into the engine's [`Sampling`], the way Python's
/// `ProcessEngine.sampling_keys` reads the request's dict: every key the pass carries becomes its
/// field and every absent key stays `None`, so the payload builder omits it from the wire. The client
/// keys are their own names; the server-internal ones ride their `_`-prefixed request keys. The
/// projection, reply and script-filter keys follow with the work that owns them.
fn sampling_from_map(map: &Map<String, Value>) -> Sampling {
    fn number(map: &Map<String, Value>, key: &str) -> Option<f64> {
        map.get(key).and_then(Value::as_f64)
    }
    fn count(map: &Map<String, Value>, key: &str) -> Option<i64> {
        map.get(key).and_then(|value| match value {
            Value::Number(number) => number
                .as_i64()
                .or_else(|| number.as_f64().map(|float| float as i64)),
            _ => None,
        })
    }
    Sampling {
        temperature: number(map, "temperature"),
        top_p: number(map, "top_p"),
        top_k: count(map, "top_k"),
        min_p: number(map, "min_p"),
        repetition_penalty: number(map, "repetition_penalty"),
        frequency_penalty: number(map, "frequency_penalty"),
        presence_penalty: number(map, "presence_penalty"),
        penalty_last_n: count(map, "penalty_last_n"),
        thinking_temperature: number(map, "thinking_temperature"),
        think_close: count(map, "think_close"),
        think_close_seq: count(map, "think_close_seq"),
        seed: count(map, "seed"),
        tfs: number(map, "tfs"),
        typical: number(map, "typical"),
        top_a: number(map, "top_a"),
        xtc_probability: number(map, "xtc_probability"),
        xtc_threshold: number(map, "xtc_threshold"),
        dynatemp_min: number(map, "dynatemp_min"),
        dynatemp_max: number(map, "dynatemp_max"),
        dynatemp_exponent: number(map, "dynatemp_exponent"),
        smoothing_factor: number(map, "smoothing_factor"),
        smoothing_curve: number(map, "smoothing_curve"),
        grammar: map.get(GRAMMAR_KEY).cloned(),
        gprompt: count(map, GPROMPT_KEY),
        logit_bias: map.get(BIAS_KEY).and_then(logit_bias_from),
        logprobs: count(map, LOGPROBS_KEY),
    }
}

/// The request's checked logit-bias map (`_logit_bias`): token ids as the object's keys, each a bias.
/// Mirrors `normalize` in `serve/api/logit_bias.py`, which the handler has already run, so an
/// unparseable key or value is skipped rather than refused.
fn logit_bias_from(value: &Value) -> Option<BTreeMap<i64, f64>> {
    let object = value.as_object()?;
    let mut bias = BTreeMap::new();
    for (token, weight) in object {
        let (Ok(id), Some(weight)) = (token.parse::<i64>(), weight.as_f64()) else {
            continue;
        };
        bias.insert(id, weight);
    }
    Some(bias)
}

/// The per-request reader: drain the lifetime reader's stdout channel into the run's queues, routing
/// each line exactly as [`crate::engine_run::run_reader`] does — the role Python's reader thread
/// plays (`process.py`'s `start_reader`). It differs from `run_reader` in one way, forced by the
/// per-request run: it stops at the request's terminal line — a `DONE`/`ERR` reply or a fatal
/// verifier line — or at the engine's EOF, so the next request's reader can take the stdout channel,
/// then publishes the EOF sentinel to every queue, as `run_reader`'s `finally` does. INFO/READY/VIDEO
/// are start-up lines and do not appear mid-request.
async fn feed_run_stdout(
    stdout_rx: Arc<Mutex<mpsc::Receiver<EngineLine>>>,
    run: Arc<EngineRun>,
    console: Arc<ConsoleLines>,
) {
    let mut receiver = stdout_rx.lock().await;
    let batch = run.queues().slot_q.len();
    let mut last_line: Option<String> = None;
    loop {
        let line = match receiver.recv().await {
            Some(EngineLine::Other(text)) => text,
            Some(EngineLine::Eof) | None => break,
            // INFO/READY/VIDEO do not appear mid-request; ignore anything stray rather than fail.
            Some(_) => continue,
        };
        let normalized = engine_line(&line);
        let routed = route(&normalized, batch);
        run.state().lock().unwrap().apply(&routed, &normalized, batch, monotonic_secs());
        let terminal = match &routed {
            Route::Control => {
                run.queues().lines.put_line(normalized.clone());
                // `SoloRun::feed` ends the run on a line starting DONE or ERR; stop here so the next
                // request's reader can take the stdout channel.
                normalized.starts_with(DONE_KEYWORD) || normalized.starts_with(ERR_KEYWORD)
            }
            Route::Prompt => {
                run.queues().prompt_q.put_line(normalized.clone());
                false
            }
            Route::Trace => {
                run.queues().trace_q.put_line(normalized.clone());
                false
            }
            Route::Cache => {
                run.queues().cache_q.put_line(normalized.clone());
                false
            }
            Route::Slot { slot, .. } => {
                run.queues().slot_q[*slot].put_line(normalized.clone());
                false
            }
            Route::Console => {
                // Python's reader feeds the engine's console every console line
                // (`process_run.py:107-108`: `self.console.feed(line)`); the console accumulates on
                // the engine, so the per-request reader feeds the engine's console here.
                console.feed(&normalized, monotonic_secs());
                false
            }
            Route::Fatal(_) => {
                // The engine may stay alive but takes no more requests: end it, as `run_reader` does.
                if let Some(proc) = run.proc() {
                    proc.terminate();
                }
                true
            }
            // Auto/Info/Conversation/Wait update state only; they are not replies.
            _ => false,
        };
        last_line = Some(normalized);
        if terminal {
            break;
        }
    }
    // Python's `finally`: the run has ended; publish EOF to every queue so a waiting request wakes.
    run.state().lock().unwrap().finish(last_line.as_deref());
    let queues = run.queues();
    queues.lines.put_eof();
    queues.prompt_q.put_eof();
    queues.trace_q.put_eof();
    queues.cache_q.put_eof();
    for queue in &queues.slot_q {
        queue.put_eof();
    }
}

/// The batched engine's lifetime reader: drain the lifetime reader's stdout channel into the SHARED
/// run's queues for the engine's whole life, routing each line exactly as [`feed_run_stdout`] does.
/// It differs in one way, forced by the shared run: it does not stop at a request's `DONE`/`ERR`
/// reply, because one shared run serves many concurrent requests and one request's terminal line is
/// not the engine's — the control lines go to the shared control queue and every request's reader
/// picks its own terminal out of them. It ends only at a fatal verifier line or the engine's EOF,
/// then publishes the EOF sentinel to every queue. Python's reader thread (`process.py`'s
/// `start_reader`) plays this role on a batched engine, for the life of the process.
async fn feed_run_batched(
    stdout_rx: Arc<Mutex<mpsc::Receiver<EngineLine>>>,
    run: Arc<EngineRun>,
    console: Arc<ConsoleLines>,
) {
    let mut receiver = stdout_rx.lock().await;
    let batch = run.queues().slot_q.len();
    let mut last_line: Option<String> = None;
    loop {
        let line = match receiver.recv().await {
            Some(EngineLine::Other(text)) => text,
            Some(EngineLine::Eof) | None => break,
            // INFO/READY/VIDEO do not appear mid-request; ignore anything stray rather than fail.
            Some(_) => continue,
        };
        let normalized = engine_line(&line);
        let routed = route(&normalized, batch);
        run.state().lock().unwrap().apply(&routed, &normalized, batch, monotonic_secs());
        let terminal = match &routed {
            Route::Control => {
                // The control lines are shared: a request's DONE/ERR ends THAT request, not the
                // shared run, so the feeder keeps draining for the engine's whole life.
                run.queues().lines.put_line(normalized.clone());
                false
            }
            Route::Prompt => {
                run.queues().prompt_q.put_line(normalized.clone());
                false
            }
            Route::Trace => {
                run.queues().trace_q.put_line(normalized.clone());
                false
            }
            Route::Cache => {
                run.queues().cache_q.put_line(normalized.clone());
                false
            }
            Route::Slot { slot, .. } => {
                run.queues().slot_q[*slot].put_line(normalized.clone());
                false
            }
            Route::Console => {
                // Python's reader feeds the engine's console every console line; the console
                // accumulates on the engine, so the lifetime reader feeds it here.
                console.feed(&normalized, monotonic_secs());
                false
            }
            Route::Fatal(_) => {
                // The engine may stay alive but takes no more requests: end it, as `run_reader` does.
                if let Some(proc) = run.proc() {
                    proc.terminate();
                }
                true
            }
            // Auto/Info/Conversation/Wait update state only; they are not replies.
            _ => false,
        };
        last_line = Some(normalized);
        if terminal {
            break;
        }
    }
    // Python's `finally`: the run has ended; publish EOF to every queue so a waiting request wakes.
    run.state().lock().unwrap().finish(last_line.as_deref());
    let queues = run.queues();
    queues.lines.put_eof();
    queues.prompt_q.put_eof();
    queues.trace_q.put_eof();
    queues.cache_q.put_eof();
    for queue in &queues.slot_q {
        queue.put_eof();
    }
}

// ---------------------------------------------------------------------------
// The engine's control commands: one command line out, its reply line back
//
// Python's `EngineControl` (`serve/engine/process_control.py`) sends a control command over the
// engine's stdin and reads its reply off the shared control lines (`_vram_command`) or off the
// command's own queue (`trace`, `clear_cache`). Here the reply is read off the engine's stdout
// channel directly: the exchange holds `request_lock` for its whole duration, so — exactly as a
// request's read loop does — no other reader is on the channel and the reply cannot be confused
// with a request's lines. The alive check is inlined rather than routed through `EngineFacts::alive`
// so the runtime crossing the seam enters below does not nest.
// ---------------------------------------------------------------------------

/// The reply prefixes and the timeouts of the control commands, mirroring the `timeout` defaults of
/// `EngineControl.vram`/`trim`/`trace`/`clear_cache` in `serve/engine/process_control.py`.
const VRAM_REPLY_PREFIX: &str = "VRAM ";
const TRIM_REPLY_PREFIX: &str = "TRIM ";
const TRACE_REPLY_PREFIX: &str = "TRACE ";
const CACHE_REPLY_PREFIX: &str = "CACHE ";
const VRAM_TIMEOUT_S: f64 = 120.0;
const TRIM_TIMEOUT_S: f64 = 300.0;
const TRACE_TIMEOUT_S: f64 = 15.0;
const CACHE_TIMEOUT_S: f64 = 300.0;
/// Python's `sleep(timeout=120.0)` and `wake(timeout=120.0)` defaults
/// (`process_control.py:271`, `:290`): the SLEEP and WAKE exchanges ride the VRAM family's reply
/// shape and patience — the engine's expert cache moves out on SLEEP and back on WAKE, and the
/// driver's state move rides with them.
const SLEEP_TIMEOUT_S: f64 = 120.0;
const WAKE_TIMEOUT_S: f64 = 120.0;

impl Engine {
    /// Send one control command and collect the engine's reply line, as Python's `_vram_command` does:
    /// the engine is alive-checked, the command goes over stdin as one line, and the reply is read off
    /// the engine's stdout until it carries `reply_prefix`, an `ERR` refusal, the engine ends, or the
    /// timeout expires. Returns the raw reply line (the caller parses its figures); the `Err` is the
    /// Python `ValueError` (an `ERR` reply, `ControlFailure::Refused`), `EngineDied`
    /// (`ControlFailure::Engine`) or `TimeoutError` (`ControlFailure::Timeout`) the command raises.
    ///
    /// `retire_on_timeout` is Python's `_retire` on a `_vram_command` timeout — a late reply would leave
    /// the command stream unsafe to reuse — which the VRAM/TRIM family sets and `trace`/`clear_cache`
    /// leave off (their late answer is still queued and runs when the engine reaches it). `what` names
    /// the command in the failure messages: Python's `command.split()[0]` for the `_vram_command`
    /// family and the whole command for TRACE/CACHE CLEAR.
    fn control_command(
        &self,
        command: &str,
        what: &str,
        reply_prefix: &str,
        timeout_s: f64,
        retire_on_timeout: bool,
    ) -> Result<String, ControlFailure> {
        self.block_on_server(move |runtime| {
            // Serialise against generation and the other control commands: the engine answers one
            // control command at a time, and holding the lock is what keeps this exchange's reply off
            // the interleaving path of a request's lines.
            let _request_guard = runtime.block_on(self.request_lock.lock());
            runtime.block_on(async {
                // Python: `if not self.alive(): raise EngineDied("the engine is not running")`.
                if !matches!(self.child.lock().await.try_wait(), Ok(None)) {
                    return Err(ControlFailure::Engine(ServerFailure::EngineDied(
                        "the engine is not running".to_string(),
                    )));
                }
                // Python's `_send`: the whole line plus its newline in one write. A broken pipe is the
                // engine being gone, which `_vram_command` retires and re-raises.
                {
                    let mut stdin = self.stdin.lock().await;
                    let payload = format!("{command}\n");
                    if stdin.write_all(payload.as_bytes()).await.is_err()
                        || stdin.flush().await.is_err()
                    {
                        self.retire(&format!("the {what} command failed")).await;
                        return Err(ControlFailure::Engine(ServerFailure::EngineDied(
                            "the engine is not running".to_string(),
                        )));
                    }
                }
                // The reply loop, as `_vram_command`'s: every line until this command's reply, an `ERR`
                // refusal, the engine's end, or the deadline. Lines that are not the reply (a late
                // progress line, console output) are skipped, as Python skips what is not its answer.
                //
                // A batched engine gives its stdout a single owner: `feed_run_batched` locks
                // `stdout_rx` for the engine's whole life and routes each answer to its queue —
                // TRACE to `trace_q`, CACHE to `cache_q`, and the VRAM/TRIM family to the shared
                // `lines` queue (Python's `_vram_command` reads `self.lines`; `trace` and
                // `clear_cache` read their own queue). This exchange holds `request_lock`, so it is
                // the only reader on that queue. A solo engine (no batch slots) has no lifetime
                // reader, so it reads `stdout_rx` directly, below.
                if self.batch() > 0 {
                    let run = self.batch_run();
                    let queue = if reply_prefix == TRACE_REPLY_PREFIX {
                        Arc::clone(&run.queues().trace_q)
                    } else if reply_prefix == CACHE_REPLY_PREFIX {
                        Arc::clone(&run.queues().cache_q)
                    } else {
                        Arc::clone(&run.queues().lines)
                    };
                    let deadline = tokio::time::Instant::now() + Duration::from_secs_f64(timeout_s);
                    loop {
                        let wait = deadline.saturating_duration_since(tokio::time::Instant::now());
                        match queue.get_timeout(wait) {
                            Ok(QueueItem::Line(text)) => {
                                let trimmed = text.trim();
                                if trimmed.starts_with(reply_prefix) {
                                    return Ok(trimmed.to_string());
                                }
                                if let Some(message) = trimmed.strip_prefix(ERR_KEYWORD) {
                                    let message = message.trim();
                                    return Err(ControlFailure::Refused(
                                        if message.is_empty() {
                                            format!("the engine refused the {what} command")
                                        } else {
                                            message.to_string()
                                        },
                                    ));
                                }
                                // Not this command's reply: skip it, as Python skips what is not its
                                // answer.
                            }
                            // The wake sentinel carries no line: re-check and keep waiting.
                            Ok(QueueItem::Wake) => continue,
                            // The engine ended without answering: `_vram_command`'s `EngineDied("the engine ended")`.
                            Ok(QueueItem::Eof) => {
                                return Err(ControlFailure::Engine(ServerFailure::EngineDied(
                                    "the engine ended".to_string(),
                                )));
                            }
                            Err(QueueEmpty) => {
                                if retire_on_timeout {
                                    self.retire(&format!("the {what} command timed out")).await;
                                    return Err(ControlFailure::Engine(ServerFailure::EngineDied(
                                        format!("the engine did not answer the {what} command"),
                                    )));
                                }
                                return Err(ControlFailure::Timeout(format!(
                                    "the engine did not answer the {what} command"
                                )));
                            }
                        }
                    }
                }
                let mut stdout_rx = self.stdout_rx.lock().await;
                let deadline = tokio::time::Instant::now() + Duration::from_secs_f64(timeout_s);
                loop {
                    let wait = deadline.saturating_duration_since(tokio::time::Instant::now());
                    match tokio::time::timeout(wait, stdout_rx.recv()).await {
                        Ok(Some(EngineLine::Other(text))) => {
                            let line = engine_line(&text);
                            let trimmed = line.trim();
                            if trimmed.starts_with(reply_prefix) {
                                return Ok(trimmed.to_string());
                            }
                            if let Some(message) = trimmed.strip_prefix(ERR_KEYWORD) {
                                let message = message.trim();
                                return Err(ControlFailure::Refused(
                                    if message.is_empty() {
                                        format!("the engine refused the {what} command")
                                    } else {
                                        message.to_string()
                                    },
                                ));
                            }
                        }
                        // The engine ended without answering: `_vram_command`'s `EngineDied("the engine ended")`.
                        Ok(Some(EngineLine::Eof)) | Ok(None) => {
                            return Err(ControlFailure::Engine(ServerFailure::EngineDied(
                                "the engine ended".to_string(),
                            )));
                        }
                        // INFO/READY/VIDEO are start-up lines; they do not appear here.
                        Ok(Some(_)) => continue,
                        Err(_) => {
                            if retire_on_timeout {
                                self.retire(&format!("the {what} command timed out")).await;
                                return Err(ControlFailure::Engine(ServerFailure::EngineDied(
                                    format!("the engine did not answer the {what} command"),
                                )));
                            }
                            return Err(ControlFailure::Timeout(format!(
                                "the engine did not answer the {what} command"
                            )));
                        }
                    }
                }
            })
        })
    }

    /// Python's `with self.sleep_lock:` (`process.py:300`): the lifecycle exchanges — sleep, wake,
    /// unload, close, discard — run one at a time. Python's lock is reentrant (discard takes it,
    /// then unload, then close each take it again); this port models that reentrancy with locked
    /// inner methods, so the lock itself is plain. A poisoned lock is Python's: the lock outlives
    /// any panic that held it.
    fn sleep_guard(&self) -> std::sync::MutexGuard<'_, ()> {
        self.sleep_lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Python's `_kill_silent` (`process.py:848`): end the child and wait for it, ignoring a child
    /// already going or one that outlives the wait — `restart()`/`close()` handles one still
    /// exiting. The runtime crossing carries the child lock across the synchronous seam exactly as
    /// [`EngineFacts::alive`] does.
    fn kill_silent(&self) {
        self.block_on_server(|runtime| {
            runtime.block_on(async {
                let mut child = self.child.lock().await;
                let _ = child.start_kill();
                let _ = tokio::time::timeout(QUIT_TIMEOUT, child.wait()).await;
            });
        });
    }
}

/// Parse the `key=value` figures off a control reply's words after its first, as Python's
/// `_vram_command` and `clear_cache` do: a whole-number value becomes a number, anything else stays
/// the string it is.
fn reply_figures(line: &str) -> Map<String, Value> {
    let mut out = Map::new();
    for word in line.split_whitespace().skip(1) {
        if let Some((key, value)) = word.split_once('=') {
            out.insert(
                key.to_string(),
                match value.parse::<i64>() {
                    Ok(number) => Value::from(number),
                    Err(_) => Value::String(value.to_string()),
                },
            );
        }
    }
    out
}

// ---------------------------------------------------------------------------
// The engine as the service's engine seam — the facts half of the EngineControl surface.
//
// `ServiceCore` reads the engine live through the `EngineFacts` seam (`crate::service_core`), the
// Rust counterpart of Python's `getattr(engine, ...)` reads. This is the production implementation
// over the resident `Engine`: the facts the engine states at start-up — the context size from its
// READY line, its `INFO` facts, and the slot count parsed from `batch_slots`.
//
// The `generate` bridge below lands the production `EngineFacts::generate` (p4-engine-control): it
// drives `engine_solo::generate_once` over the live engine, so the server serves a completion over a
// real engine instead of the trait default's zero tokens. The sleep/wake seam below lands the
// lifecycle exchange over the real child — the driver's checkpoint/restore with the SLEEP/WAKE
// commands — and the state reads that go with it (`asleep`/`restore_s`/`death_note`). The unload
// family (`supports_unload`/`unload`/`close`/`discard`/`reap`/`unloaded`) lands below too: the
// QUIT/terminate/kill ladder over the real child. The run figures the generate bridge persists
// (`last`/`gen`/`progress`/`prefill_tok_s_mean`/`prompt_progress`) and the console the slot table
// and metrics read (`console`, fed by the per-request reader) land with it; `window_stats` and
// `queue_depth` — the engine's slot machinery — and the rest (`restart`/`apply_vram_reserve`/
// `log_path`/`exit_code`/`load_status`) follow with the wider EngineControl port; until then the
// trait's defaults stand in, so an engine that cannot be asked reads as "does not report it",
// exactly as Python's `getattr` defaults do.
// ---------------------------------------------------------------------------
impl EngineFacts for Engine {
    /// The context size the engine reported at READY (Python's `engine.max_context`).
    fn max_context(&self) -> u64 {
        self.max_context()
    }

    /// Python's `hasattr(engine, "restart")` (`process.py:660`): the process engine restarts, so
    /// the console's `/props` reports `models_autoload` true for it.
    fn supports_restart(&self) -> bool {
        true
    }

    /// Python's `engine.takes_text` (`process.py:148`): the process engine tokenizes a text prompt
    /// (sent as GENT) when it stated `INFO text_prompt`, so a text-only prompt is sent as text and the
    /// engine settles its count. An engine that stated none takes ids only.
    fn takes_text(&self) -> bool {
        self.takes_text_prompt()
    }

    /// The engine's slot count (Python's `engine.batch`): the `batch_slots` INFO fact it reported at
    /// start-up, 0 when it reported none — the same fact [`Engine::batch`] parses.
    fn batch(&self) -> u64 {
        self.batch() as u64
    }

    /// Python's `EngineSlots.queue_depth` (`process_slots.py:366-369`): requests waiting for the
    /// engine or a free slot — the held [`SlotState`]'s real count, `waiting + admission.len()`.
    /// What fills that count is the batched path's admission (`_take_control`, the
    /// `AdmissionQueue.join` line, `process_batch.py:246`) — a later slice; a solo engine's line
    /// is always empty, so this reads `Some(0)`, the real figure Python's solo engine states.
    fn queue_depth(&self) -> Option<i64> {
        Some(self.slots.lock().unwrap_or_else(|e| e.into_inner()).queue_depth() as i64)
    }

    /// The engine's `INFO` facts gathered during start-up (Python's `engine.info`, which the engine
    /// always carries). The start-up parses each fact into a string, so they are handed on as JSON
    /// strings.
    fn info(&self) -> Option<Map<String, Value>> {
        let mut info = Map::new();
        for (key, value) in self.info.lock().unwrap_or_else(|e| e.into_inner()).iter() {
            info.insert(key.clone(), Value::String(value.clone()));
        }
        Some(info)
    }

    /// The context the engine stated when it last came up (Python's `self.known_ctx`,
    /// `process.py:467`): `_activate` sets it from the READY's context and `_start` never resets
    /// it, so it survives a failed restart — the service's `again` check reads it to tell a first
    /// load from a load after the engine died.
    fn known_ctx(&self) -> u64 {
        self.known_ctx.load(Ordering::SeqCst)
    }

    /// Python's `ProcessEngine.generate` driving `_generate_once`: bridge one pass to
    /// [`generate_once`] over the live engine. The pass's prompt, cap, sampling and events become the
    /// [`SoloRequest`]/[`SoloEngine`] the run reads; the engine's stdin and child are reached through
    /// the synchronous adapters above, and the lifetime reader's stdout channel is drained into the
    /// per-request run's queues by [`feed_run_stdout`]. This is the production `impl` the trait
    /// default (an engine that generates nothing and drains at once) stood in for until now.
    fn generate(
        &self,
        pass: &mut EnginePass<'_>,
        emit: &mut dyn FnMut(SoloYield) -> SoloFlow,
    ) -> Result<(), SoloFailure> {
        // The engine's primitives (the request lock, stdin, the child) are tokio's, and this seam is
        // synchronous: the service pipeline calls it from a runtime worker — the async handler calls
        // `run_raw` directly — where a bare `block_on` panics with "cannot start a runtime from within
        // a runtime". `block_in_place` tells the runtime this worker is blocking, so the bridge's
        // `block_on` calls and the Condvar wait inside `generate_once` run while the lifetime reader
        // and the per-request feeder drive the engine on the other workers. The encode seam makes the
        // same crossing from a dedicated blocking thread. [`Engine::block_on_server`] makes the
        // crossing from a bare thread too — entering its runtime context, which is what the
        // `Handle::current()` calls inside the bridge below need — so this seam does not depend on
        // its caller's position. The bridge drives its own `block_on` per pipe access, so the
        // crossing hands it the context rather than wrapping it in a future of its own.
        self.block_on_server(move |_runtime| self.generate_blocking(pass, emit))
    }

    /// Python's `Engine.alive`: whether the engine's process is still running. `ServiceCore::loaded`
    /// reads it (`alive().unwrap_or(true)`), so an engine that does not answer would read as loaded
    /// forever; the child's own state is the truth. This is the one engine seam that reaches the async
    /// child, so it is the one that must cross onto a runtime — and its callers are not all runtime
    /// workers: the telemetry sampler's and the VRAM worker's are bare threads. A worker blocks in
    /// place, yielding itself so the lifetime reader and the per-request feeder keep driving the
    /// engine; a bare thread blocks directly on the runtime [`start`] captured in [`Engine::rt`].
    /// Python's `Engine.alive` is a plain `proc.poll()`; this is the tokio crossing that stands in.
    fn alive(&self) -> Option<bool> {
        Some(self.block_on_server(|runtime| {
            runtime.block_on(async { matches!(self.child.lock().await.try_wait(), Ok(None)) })
        }))
    }

    /// Python's `engine.can_sleep`: whether the driver can suspend the process at all — the same read
    /// `EngineControl.can_sleep` makes (`suspend.available()`), so an engine on a driver without the
    /// cgroup seam keeps the "cannot sleep" behaviour.
    fn can_sleep(&self) -> bool {
        suspend::available()
    }

    /// Python's `self.asleep` (`process_control.py:288`): the engine gave its VRAM back and is parked.
    fn asleep(&self) -> bool {
        self.asleep.load(Ordering::SeqCst)
    }

    /// Python's `EngineControl.sleep` (`process_control.py:271`): the SLEEP command gives the expert
    /// cache's VRAM back, then the driver moves the rest of the engine's GPU state to host memory
    /// and releases the VRAM. `ram_check` — asked once the cache is down — says why the rest would
    /// not fit in RAM; on a refusal the engine wakes itself back and returns it, as it was.
    fn sleep(&self, ram_check: &dyn Fn() -> Result<(), ControlFailure>) -> Result<(), ControlFailure> {
        // Python: `with self.sleep_lock:`.
        let _sleep_guard = self.sleep_guard();
        // Python: `out = self._vram_command("SLEEP", timeout)` — the VRAM family's reply shape.
        self.control_command("SLEEP", "SLEEP", VRAM_REPLY_PREFIX, SLEEP_TIMEOUT_S, true)?;
        // Python: `why = ram_check() ...; held = None; if why is None: held = process_by_gpu;
        //          why = suspend.suspend(...)`.
        let mut why = ram_check().err();
        let mut parked = None;
        if why.is_none() {
            let pid = self.pid().unwrap_or(0);
            // What the driver is about to move out of VRAM, per card (Python's `vram.process_by_gpu`).
            parked = vram::process_by_gpu(pid, None).map(|held| held.into_iter().collect());
            why = suspend::suspend(pid as i32).map(ControlFailure::Refused);
        }
        if let Some(why) = why {
            // Python: the engine wakes itself back, then the refusal is raised — a RamShort keeps
            // its numbers, and so does its variant here.
            self.control_command("WAKE", "WAKE", VRAM_REPLY_PREFIX, SLEEP_TIMEOUT_S, true)?;
            return Err(why);
        }
        *self.parked.lock().unwrap_or_else(|e| e.into_inner()) = parked;
        self.asleep.store(true, Ordering::SeqCst);
        Ok(())
    }

    /// Python's `EngineControl.wake` (`process_control.py:290`): the driver puts the GPU state back,
    /// then the WAKE command refills the expert cache from RAM. `vram_check` — asked first — says
    /// why the VRAM the state needs is not free (`WakeBlocked`: the engine untouched and still
    /// asleep). When the GPU state or the caches cannot come back, the engine is ended here and its
    /// death note is the failed wake, so the caller's load starts it again at once.
    fn wake(
        &self,
        vram_check: &dyn Fn(Option<&HashMap<u32, u64>>) -> Option<String>,
    ) -> Result<(), ServerFailure> {
        // Python: `with self.sleep_lock:`.
        let _sleep_guard = self.sleep_guard();
        // Python: `why = vram_check(self.parked) if vram_check is not None else None`.
        let parked = self.parked.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if let Some(why) = vram_check(parked.as_ref()) {
            return Err(ServerFailure::WakeBlocked(why));
        }
        // Python: `t = time.time(); why = suspend.resume(self.proc.pid);
        //          self.restore_s = time.time() - t`.
        let pid = self.pid().unwrap_or(0);
        let started = std::time::Instant::now();
        let why = suspend::resume(pid as i32);
        self.restore_s
            .store(started.elapsed().as_secs_f64().to_bits(), Ordering::SeqCst);
        let mut why = why;
        if why.is_none() {
            // Python: the engine is awake and the WAKE command refills the caches. Its ValueError
            // (an ERR reply) reads as the why that ends the engine below; its EngineDied family
            // propagates — the engine is already retired by the command's own timeout path.
            self.asleep.store(false, Ordering::SeqCst);
            match self.control_command("WAKE", "WAKE", VRAM_REPLY_PREFIX, WAKE_TIMEOUT_S, true) {
                Ok(_) => return Ok(()),
                Err(ControlFailure::Refused(message)) => why = Some(message),
                // Python catches `ValueError`: a RamShort's message is its `str()`.
                Err(ControlFailure::Ram(ram)) => why = Some(ram.to_string()),
                Err(ControlFailure::Engine(failure)) => return Err(failure),
                // Unreachable: the VRAM family retires on a timeout, so Python raises EngineDied here.
                Err(ControlFailure::Timeout(message)) => {
                    return Err(ServerFailure::EngineDied(message));
                }
            }
        }
        // Python: `self.asleep = False; self.silent_note = f"waking the model failed ({why})";
        //          self.ended = True; self._kill_silent(self.proc); raise EngineDied(why)`.
        self.asleep.store(false, Ordering::SeqCst);
        let why = why.unwrap_or_default();
        *self.silent_note.lock().unwrap_or_else(|e| e.into_inner()) =
            Some(format!("waking the model failed ({why})"));
        self.ended.store(true, Ordering::SeqCst);
        self.kill_silent();
        Err(ServerFailure::EngineDied(why))
    }

    /// Python's `engine.restore_s`: the seconds the driver's state restore took; 0.0 until a wake.
    fn restore_s(&self) -> f64 {
        f64::from_bits(self.restore_s.load(Ordering::SeqCst))
    }

    /// Python's `engine.death_note()` (`process.py:567`): why the engine last ended. A silent note
    /// — a retirement or a failed wake — is the answer; the Python then falls back to the engine's
    /// log-file tail and exit status, which this engine's stderr ring does not retain, so it reads
    /// "" until that port lands.
    fn death_note(&self) -> String {
        self.silent_note
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .unwrap_or_default()
    }

    /// Python's `hasattr(engine, "unload")` (`process.py:628`): the production engine answers the
    /// unload seam, so the service's unload path runs instead of skipping it.
    fn supports_unload(&self) -> bool {
        true
    }

    /// Python's `getattr(engine, "unloaded", False)` (`process.py:631`): the engine was explicitly
    /// unloaded, not crashed.
    fn unloaded(&self) -> bool {
        self.unloaded.load(Ordering::SeqCst)
    }

    /// Python's `Engine.unload()` (`process.py:628`): release a loaded engine's resources without
    /// restarting it — close under the sleep lock, then `unloaded = True`. The `Err` is Python's
    /// `EngineStuck` from the close.
    fn unload(&self) -> Result<(), ServerFailure> {
        // Python: `with self.sleep_lock:` — reentrant into close; the locked inner method stands in
        // for the reentrancy, as in `sleep`/`wake`.
        let _sleep_guard = self.sleep_guard();
        self.block_on_server(|runtime| {
            runtime
                .block_on(async { self.close_locked().await })
                .map_err(ServerFailure::EngineStuck)
        })?;
        self.unloaded.store(true, Ordering::SeqCst);
        Ok(())
    }

    /// Python's `Engine.close()` (`process.py:875`): end the engine — QUIT, then terminate, then
    /// kill, 20 s each; `EngineStuck` if it still runs.
    fn close(&self) -> Result<(), String> {
        // Python: `with self.sleep_lock: self._close()`.
        let _sleep_guard = self.sleep_guard();
        self.block_on_server(|runtime| runtime.block_on(async { self.close_locked().await }))
    }

    /// Python's `Engine.discard()` (`process.py:636`): end a parked engine without giving its GPU
    /// state back — the VRAM it left is in use by another model, so it is killed where it sleeps
    /// and its RAM-only conversations are lost. Then the unload, as Python's does.
    fn discard(&self) -> Result<(), String> {
        let _sleep_guard = self.sleep_guard();
        self.block_on_server(|runtime| {
            runtime.block_on(async {
                // Python: `if self.asleep and self.proc is not None: self.asleep = False;
                //          proc.kill(); proc.wait(20)` — best effort. A parked engine gets no QUIT
                // (its CUDA state is gone) and no state back; it is killed where it sleeps.
                if self.asleep.swap(false, Ordering::SeqCst) {
                    self.signal_child(libc::SIGKILL).await;
                    let _ = self.wait_exited(QUIT_TIMEOUT).await;
                }
                // Python: `self.unload()` — the close under the same lock, then the flag.
                self.close_locked().await?;
                self.unloaded.store(true, Ordering::SeqCst);
                Ok(())
            })
        })
    }

    /// Python's `Engine.reap()` (`process.py:855`): collect the child of an engine that already
    /// ended (a retirement, a stall, a crash) — it may still be releasing GPU/RAM, and the load
    /// path's free-VRAM check would otherwise blame another program. A live child is left to its
    /// own end; an already-closed engine has no child left.
    fn reap(&self) -> Result<(), ServerFailure> {
        let _sleep_guard = self.sleep_guard();
        self.block_on_server(|runtime| {
            runtime.block_on(async {
                // Python: `if self.proc is not None and not self.alive(): self._reaped =
                //          self.proc; self.close()`. The `_reaped` returncode — kept for the
                // death note — awaits that port.
                if self.ended.load(Ordering::SeqCst) || self.alive().await {
                    return Ok(());
                }
                self.close_locked().await.map_err(ServerFailure::EngineStuck)
            })
        })
    }

    /// Python's `getattr(engine, "last", None)` (`process.py:337`): the most recent DONE's figures —
    /// the generate bridge persists each completed run's state, stamped with the durable rebind
    /// generation. `None` until the first run completes.
    fn last(&self) -> Option<RunState> {
        self.run_figs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .last
            .clone()
    }

    /// Python's `getattr(engine, "gen", ...)` (`process.py:302`): the engine process's generation —
    /// this engine reports the one activation it has had.
    fn gen(&self) -> Option<i64> {
        Some(self.gen.load(Ordering::SeqCst) as i64)
    }

    /// Python's `getattr(engine, "progress", None)` (`process.py:343`): the engine-level `(read,
    /// total)` of the last PP/PL line of any request — the latest run's, `None` until a run has
    /// read a prompt.
    fn progress(&self) -> Option<(i64, i64)> {
        self.run_figs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .progress
    }

    /// Python's `getattr(engine, "prefill_tok_s_mean", ...)` (`process.py:342`): the engine-level
    /// prefill mean from the last PL line — the latest run's, `None` until a run has stated one.
    fn prefill_tok_s_mean(&self) -> Option<f64> {
        self.run_figs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .prefill_tok_s_mean
    }

    /// Python's `engine.prompt_progress()` (`process.py:244`): the prompt-read state — Python keeps
    /// it thread-local (the request thread's own read); this engine-level seam reports the latest
    /// run's, so a read during a pass sees the previous pass's state until the pass completes. The
    /// state is empty until a PP/PL/RESUME line fills it, as Python's `tl.state` is.
    fn prompt_progress(&self) -> Option<ProgressState> {
        Some(
            self.run_figs
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .prompt_state
                .clone(),
        )
    }

    /// Python's `ProcessEngine.window_stats` (`process.py:203-205`): the `(windows, tokens)` of
    /// the batch windows the engine run in progress counted off its `BT` lines. Python keeps them
    /// thread-local (`tl.windows`/`tl.tokens`) and the batched path fills them — `_count_window`
    /// on a `BT` line (`process_batch.py:461`), `_reset_windows` at a run's start
    /// (`process_batch.py:29`) — and that port lands with the batched path; this engine-level
    /// seam then reports the latest run's, exactly as it does for `prompt_progress` above. Until
    /// then a solo engine never counts a window: the figures read `(0, 0)`, the
    /// `getattr(tl, "windows", 0)` default Python's own solo engine returns.
    fn window_stats(&self) -> Option<(i64, i64)> {
        let figs = self.run_figs.lock().unwrap_or_else(|e| e.into_inner());
        Some((figs.windows, figs.tokens))
    }

    /// Python's `engine.console` (`process.py:172`): the console the slot table, the metrics and the
    /// Prometheus snapshot read their per-slot and per-expert figures from. Python keeps it on the
    /// engine's cached run, so it accumulates across requests; this engine's console is its own and
    /// the per-request reader feeds it (Python's reader feeds it from `process_run.py:107-108`).
    fn console(&self) -> Option<Arc<ConsoleLines>> {
        Some(Arc::clone(&self.console))
    }

    /// Python's `engine.proc.pid`: the engine process's PID, for the sleep's RAM check and the
    /// unload's accounting.
    fn pid(&self) -> Option<u32> {
        self.block_on_server(|runtime| runtime.block_on(async { self.child.lock().await.id() }))
    }

    /// Python's `engine.held_mib()`: the RAM the engine's process holds besides file-backed pages —
    /// anonymous plus shared, summed from its `/proc/PID/status` — and `None` where that is
    /// unreadable or missing either figure, exactly as Python's `held_mib` returns `None`.
    fn held_mib(&self) -> Option<i64> {
        let pid = self.pid()?;
        let status = std::fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
        let mut total_kb: i64 = 0;
        let mut found = 0;
        for line in status.lines() {
            for key in ["RssAnon", "RssShmem"] {
                if let Some(rest) = line.strip_prefix(&format!("{key}:")) {
                    if let Some(kb) = rest
                        .split_whitespace()
                        .next()
                        .and_then(|value| value.parse::<i64>().ok())
                    {
                        total_kb += kb;
                        found += 1;
                    }
                }
            }
        }
        (found == 2).then(|| total_kb >> 10)
    }

    /// Python's `hasattr(engine, "trim")`: the production engine answers the TRIM command.
    fn supports_trim(&self) -> bool {
        true
    }

    /// Python's `engine.trim()`: the TRIM command's free-RAM figures, parsed off its reply exactly as
    /// `_vram_command` parses them.
    fn trim(&self) -> Result<Map<String, Value>, ControlFailure> {
        let reply = self.control_command("TRIM", "TRIM", TRIM_REPLY_PREFIX, TRIM_TIMEOUT_S, true)?;
        Ok(reply_figures(&reply))
    }

    /// Python's `hasattr(engine, "trace")`: the production engine answers the TRACE command.
    fn supports_trace(&self) -> bool {
        true
    }

    /// Python's `engine.trace()`: the flight recorder's answer. `trace` reads `TRACE path=<file>` as
    /// `{"path": ...}` and `TRACE ERR <reason>` as its `ValueError`.
    fn trace(&self) -> Result<Map<String, Value>, ControlFailure> {
        let reply =
            self.control_command("TRACE", "TRACE", TRACE_REPLY_PREFIX, TRACE_TIMEOUT_S, false)?;
        let reply = reply.trim();
        if let Some(path) = reply.strip_prefix("TRACE path=") {
            let mut out = Map::new();
            out.insert("path".to_string(), Value::String(path.to_string()));
            return Ok(out);
        }
        let reason = reply.strip_prefix("TRACE ERR").map(str::trim).unwrap_or("");
        Err(ControlFailure::Refused(
            if reason.is_empty() {
                "the engine refused the trace dump".to_string()
            } else {
                reason.to_string()
            },
        ))
    }

    /// Python's `hasattr(engine, "clear_cache")`: the production engine has a conversation cache.
    fn supports_clear_cache(&self) -> bool {
        true
    }

    /// Python's `engine.clear_cache()`: the CACHE CLEAR command's emptied figures, parsed off its
    /// reply exactly as `clear_cache` parses them; `CACHE ERR <reason>` is its `ValueError`.
    fn clear_cache(&self) -> Result<Map<String, Value>, ControlFailure> {
        let reply = self.control_command(
            "CACHE CLEAR",
            "CACHE CLEAR",
            CACHE_REPLY_PREFIX,
            CACHE_TIMEOUT_S,
            false,
        )?;
        let reply = reply.trim();
        if let Some(reason) = reply.strip_prefix("CACHE ERR") {
            let reason = reason.trim();
            return Err(ControlFailure::Refused(
                if reason.is_empty() {
                    "the engine refused to clear the cache".to_string()
                } else {
                    reason.to_string()
                },
            ));
        }
        Ok(reply_figures(reply))
    }

    /// Python's `hasattr(engine, "vram")`: the production engine answers the VRAM command.
    fn supports_vram(&self) -> bool {
        true
    }

    /// Python's `engine.vram(reserve_mib)`: the VRAM command's figures, parsed off its reply exactly
    /// as `_vram_command` parses them. `Some(reserve)` resizes the expert cache to leave that much
    /// free; `None` asks for the starting reserve.
    fn vram(&self, reserve_mib: Option<i64>) -> Result<Map<String, Value>, ControlFailure> {
        let command = match reserve_mib {
            Some(reserve) => format!("VRAM {reserve}"),
            None => "VRAM".to_string(),
        };
        let reply =
            self.control_command(&command, "VRAM", VRAM_REPLY_PREFIX, VRAM_TIMEOUT_S, true)?;
        Ok(reply_figures(&reply))
    }

    /// Python's `engine.restart(tries=...)` (`process.py:660`): start the engine again after it
    /// died — a start that exits before READY is retried, `RESTART_RETRY_S` apart, for the GPU/RAM
    /// the dead engine holds to be released. `None` tries is the engine's own default (3). The
    /// `Err` is Python's `EngineStartError` — and the `EngineStuck` the close and the exit waits
    /// raise — which read as the `ServerFailure` family here.
    fn restart(&self, tries: Option<i64>) -> Result<(), ServerFailure> {
        // Python: `with self.sleep_lock: self._restart(tries)`.
        let _sleep_guard = self.sleep_guard();
        let tries = tries.unwrap_or(RESTART_TRIES);
        self.block_on_server(|runtime| {
            runtime.block_on(async { self.restart_body(tries).await })
        })
    }

    /// Python's `engine.vram(reserve_mib)` re-applied after a restart (the service's
    /// `_ensure_loaded` re-applies the last reserve): resize the expert cache to leave
    /// `reserve_mib` free. Python's caller catches `(ValueError, EngineDied)`; both read as the
    /// `ServerFailure` family's `Err` here, the engine's refusal and the death family's message
    /// riding in `EngineDied`.
    fn apply_vram_reserve(&self, reserve_mib: i64) -> Result<(), ServerFailure> {
        self.vram(Some(reserve_mib))
            .map(|_| ())
            .map_err(|failure| match failure {
                ControlFailure::Engine(failure) => failure,
                // Python's `ValueError` (an ERR reply) and the VRAM family's timeout death.
                ControlFailure::Refused(message) | ControlFailure::Timeout(message) => {
                    ServerFailure::EngineDied(message)
                }
                // Python catches `ValueError` here too: a RamShort's message is its `str()`.
                ControlFailure::Ram(ram) => ServerFailure::EngineDied(ram.to_string()),
            })
    }

    /// Python's `engine.log_path` (`process.py:296`): the engine's log file path, `None` when the
    /// engine runs without one — its stderr then rides the log ring. The log file itself — the
    /// rotation, the stamped writer and the narrator that fills `load_status` — lands with that
    /// port; this engine keeps the path the way Python's constructor does.
    fn log_path(&self) -> Option<String> {
        self.spawn.log.as_ref().map(|path| path.display().to_string())
    }

    /// Python's `engine.exit_code` (`process.py:619`): the exit code of an engine that ended —
    /// `proc.wait(timeout=5)`, negative for a signal death as Python's `returncode` is — and
    /// `None` while it runs or the wait gives up. Python's cleared `proc` (a closed engine) reads
    /// `None` there; this engine keeps its child for the post-mortem reads (`death_note`, the
    /// service's death line), so a closed engine reads its reaped child's status — and the service
    /// reads `exit_code` only for an engine that ended mid-request (its `unloaded` branch precedes
    /// it), the path where the two agree.
    fn exit_code(&self) -> Option<i64> {
        self.block_on_server(|runtime| {
            runtime.block_on(async {
                let mut child = self.child.lock().await;
                // Python: `proc.wait(timeout=5)` — an already-ended child reads its status at once.
                match child.try_wait() {
                    Ok(Some(status)) => Some(py_exit_status(&status)),
                    Ok(None) => {
                        match tokio::time::timeout(EXIT_CODE_TIMEOUT, child.wait()).await {
                            Ok(Ok(status)) => Some(py_exit_status(&status)),
                            // Python: `except subprocess.TimeoutExpired: return None`.
                            _ => None,
                        }
                    }
                    Err(_) => None,
                }
            })
        })
    }

    /// Python's `engine.load_status` (`process_run.py:29`, reached through the engine's `_run_field`
    /// delegation, `process.py:177`): the running load's progress from the engine's log — the
    /// narrator fills it through `note_load` (`process_run.py:42`) while the weights load, and
    /// `_restart` resets it (`process.py:670`). This engine runs without a log file (its stderr
    /// rides the log ring), so the narrator never fills it and it reads the empty dict Python's
    /// `log=None` engine carries — the service's `or {}` reads it as no figures.
    fn load_status(&self) -> Option<Map<String, Value>> {
        Some(self.load_status.lock().unwrap_or_else(|e| e.into_inner()).clone())
    }
}

// ---------------------------------------------------------------------------
// The restart ladder (Python's `_start`/`_activate`/`_restart`, `process.py:325-697`)
//
// Python's `restart` closes the engine and starts it again: a start that exits before READY is
// retried, for the GPU/RAM the dead engine holds to be released. The launch half
// (`spawn_engine`) is the start-up half of [`start`] and Python's `_launch`; `relaunch` is
// `_start`'s reset plus `_activate`; `restart_body` is `_restart`. `starting`/`loading` (Python's
// `prepare()` 503 flags) and the `slot_cv` notify that wakes the requests waiting through the
// restart have no seam in this port — the service's own flags answer the 503, and the batched
// path's admission is what waits on `slot_cv` — so only the engine's own state resets here.
// ---------------------------------------------------------------------------

/// The child a launch produced: the process, its stdin, and the lifetime reader's channel.
struct Spawned {
    child: Child,
    stdin: ChildStdin,
    stdout_rx: mpsc::Receiver<EngineLine>,
}

/// Python's `flag_value` (`serve/engine/flags.py:10`): the word after the last `flag`; `None` when
/// absent or when no word follows.
fn flag_value<'a>(words: &'a [String], flag: &str) -> Option<&'a str> {
    words
        .iter()
        .rposition(|word| word == flag)
        .and_then(|index| words.get(index + 1))
        .map(String::as_str)
}

/// Python's `flag_int` (`serve/engine/flags.py:16`): the whole number after the last `flag`; `None`
/// when absent or when the word is not one (`8k`) — the engine refuses that value by name, so the
/// server must not stop on it first.
fn flag_int(words: &[String], flag: &str) -> Option<i64> {
    flag_value(words, flag)?.parse().ok()
}

/// The child's exit code the way Python's `Popen.wait()` returns it (`returncode`): the exit code,
/// or the negative signal that ended it on a signal death.
fn py_exit_status(status: &std::process::ExitStatus) -> i64 {
    use std::os::unix::process::ExitStatusExt;
    match status.code() {
        Some(code) => i64::from(code),
        None => -i64::from(status.signal().unwrap_or(0)),
    }
}

/// The launch half of a start (Python's `_launch`, `process.py:394`): spawn
/// `engine_bin --serve <args>`, take the pipes, and start the stderr pump and the lifetime stdout
/// reader. The `Err` is Python's `EngineStartError` for a program that could not be started
/// (`_launch`'s `OSError` path, `process.py:403`): the process stays None, so a restart's retry
/// cannot help.
async fn spawn_engine(
    engine_bin: &Path,
    args: &[String],
    cwd: Option<&Path>,
    logs: Arc<crate::logbuf::LogBuffer>,
    env: Option<&BTreeMap<String, String>>,
) -> Result<Spawned, String> {
    let mut command = Command::new(engine_bin);
    command
        .arg("--serve")
        .args(args)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    if let Some(dir) = cwd {
        command.current_dir(dir);
    }
    if let Some(env) = env {
        // Python's `child_env` overrides (vision.py:919-927) on the inherited environment: a pool
        // replica's CUDA view (`CUDA_VISIBLE_DEVICES`) and RAM-table share token.
        command.envs(env);
    }

    // ETXTBSY ("Text file busy", os error 26): the engine binary was just written by this
    // process, and the kernel has not finished releasing the write reference on it yet — the
    // release is deferred past the write's close, so an immediate exec can still see the file
    // busy. Give the kernel a moment and retry, a few times at most.
    let mut spawned = command.spawn();
    for _ in 1..5 {
        let busy = matches!(&spawned, Err(e) if e.raw_os_error() == Some(libc::ETXTBSY));
        if !busy {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
        spawned = command.spawn();
    }
    let mut child = spawned.map_err(|e| format!("could not start {}: {e}", engine_bin.display()))?;
    let stdout = child.stdout.take().ok_or("engine stdout was not piped")?;
    let stdin = child.stdin.take().ok_or("engine stdin was not piped")?;
    let stderr = child.stderr.take().ok_or("engine stderr was not piped")?;

    // The engine's stderr feeds the log ring as `eng` for the lifetime of the process (Python's
    // `err_pump` + `ProcessEngine.stderr_sink`). It ends when the engine exits and the pipe closes.
    spawn_stderr_pump(stderr, logs.clone());

    // One task drains the engine's stdout into a channel for the lifetime of the process. During start-up
    // `wait_for_ready` consumes it up to READY; afterwards the same task keeps feeding the channel and the
    // request in flight reads from it (see `Engine::generate`).
    let (sender, receiver) = mpsc::channel::<EngineLine>(ENGINE_LINE_CHANNEL_CAPACITY);
    tokio::spawn(async move {
        let mut reader = BufReader::new(stdout).lines();
        loop {
            match reader.next_line().await {
                Ok(Some(line)) => {
                    if sender.send(parse_line(&line)).await.is_err() {
                        break;
                    }
                }
                Ok(None) | Err(_) => {
                    let _ = sender.send(EngineLine::Eof).await;
                    break;
                }
            }
        }
    });

    Ok(Spawned {
        child,
        stdin,
        stdout_rx: receiver,
    })
}

impl Engine {
    /// Python's `_start` + `_activate` (`process.py:325`, `:465`) for a restart: reset the
    /// engine's state to a fresh run, launch the engine again, wait for its READY, and activate
    /// it — the new generation's facts, the bumped generation, the STATS line. The `Err` carries
    /// Python's `EngineStartError` reason and whether the program could not be started at all
    /// (Python's `self.proc is None` — a retry cannot help, `process.py:680`).
    async fn relaunch(&self) -> Result<(), StartFailure> {
        // Python's `_start` reset (process.py:327-343): a fresh run — the engine not loaded, the
        // figures of the run that ended cleared, and the run's state reset. `unloaded` is `lazy`
        // (`False` here: a restart loads); the new `EngineRun`'s fresh `load_status`
        // (`process_run.py:29`) and cleared `silent_note` (27) are the engine's.
        self.asleep.store(false, Ordering::SeqCst);
        *self.parked.lock().unwrap_or_else(|e| e.into_inner()) = None;
        self.restore_s.store(0.0f64.to_bits(), Ordering::SeqCst);
        *self.silent_note.lock().unwrap_or_else(|e| e.into_inner()) = None;
        *self.load_status.lock().unwrap_or_else(|e| e.into_inner()) = Map::new();
        {
            let mut figs = self.run_figs.lock().unwrap_or_else(|e| e.into_inner());
            // Python: `self.last = {}`, `self.prefill_tok_s_mean = None`, `self.progress = None`
            // (process.py:337-343). The durable rebind counter (`last_gen`) is this port's own:
            // the counter it stamps must outlive the run it stamped.
            figs.last = None;
            figs.progress = None;
            figs.prefill_tok_s_mean = None;
        }
        self.unloaded.store(false, Ordering::SeqCst);
        // Python: `self.max_context = 0` before the launch (`process.py:365`) — the configured
        // `--max-context` value (334) feeds `configured_ctx`, which the panel reads; that port
        // lands with the panel's. The new READY states the engine's own context below.
        self.max_context.store(0, Ordering::SeqCst);
        self.can_stop.store(false, Ordering::SeqCst);
        *self.info.lock().unwrap_or_else(|e| e.into_inner()) = HashMap::new();

        // The launch (Python's `_launch` + the lifetime reader): the new child is the engine's
        // from now on, before READY (Python: `with self.slot_cv: self.proc = proc`, `process.py:401`).
        let Spawned {
            child,
            stdin,
            stdout_rx,
        } = match spawn_engine(
            &self.spawn.engine_bin,
            &self.spawn.args,
            self.spawn.cwd.as_deref(),
            Arc::clone(&self.logs),
            self.spawn.env.as_ref(),
        )
        .await
        {
            Ok(spawned) => spawned,
            // Python: `_launch`'s `OSError` — `self.proc` stays None; a retry cannot help.
            Err(message) => return Err(StartFailure { message, proc_none: true }),
        };
        {
            *self.child.lock().await = child;
            *self.stdin.lock().await = stdin;
            *self.stdout_rx.lock().await = stdout_rx;
        }

        // Python's `_wait_ready` (process.py:416): the new engine's start-up lines.
        let (max_context, can_stop, info) = {
            let mut receiver = self.stdout_rx.lock().await;
            match wait_for_ready(&mut receiver).await {
                Ok(values) => values,
                Err(message) => {
                    // Python's `_abort_start(kill=True)` (process.py:369/451): the start-up lines
                    // ended without READY — end the child that never came up, so the retry starts
                    // a fresh one. The engine is over until the next activation.
                    self.abort_start().await;
                    return Err(StartFailure {
                        message,
                        proc_none: false,
                    });
                }
            }
        };

        // Python's `_activate` (process.py:465): the engine's state for its new generation.
        // `known_ctx` survives a failed restart (467); the facts the new start-up gathered stand.
        self.max_context.store(max_context, Ordering::SeqCst);
        self.can_stop.store(can_stop, Ordering::SeqCst);
        *self.info.lock().unwrap_or_else(|e| e.into_inner()) = info;
        self.known_ctx.store(max_context, Ordering::SeqCst);
        // Python: the asked-vs-granted words (469-474) — "a solo engine has no batch_slots word
        // but can still serve one request" (`self.batch or 1`).
        let asked = flag_int(&self.spawn.args, "--max-running").unwrap_or(0);
        if asked != 0 {
            let batch = self.batch();
            let granted = batch.max(1);
            let mut info = self.info.lock().unwrap_or_else(|e| e.into_inner());
            info.insert("batch_slots_asked".to_string(), asked.to_string());
            info.insert("batch_slots_granted".to_string(), granted.to_string());
            if granted as i64 != asked {
                let runs = if batch != 0 {
                    batch.to_string()
                } else {
                    "one".to_string()
                };
                println!(
                    "[server] warning: {asked} running requests asked, the engine runs {runs}"
                );
            }
        }
        // Python's `_activate` (process.py:475-491): `self.ran_slots = self.batch or 1` and a
        // fresh generation's slot arrays, sized by the batch the new start-up reported
        // (`self.batch`, set from the new READY's `batch_slots` fact, process.py:448). The
        // waiters and the admission queue belong to the server across restarts (process.py:298:
        // "Waiters and their locks belong to the server, including across failed launch
        // attempts"; they are `__init__`-set at 304-309 and `_activate` never touches them), so
        // only the per-slot arrays are rebuilt here. The `SlotState`'s `gen` moves with the
        // engine's, so a slot hint from the previous engine does not survive the restart.
        {
            let mut slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
            let batch = self.batch();
            slots.gen = self.gen.load(Ordering::SeqCst) as usize + 1;
            slots.batch = batch;
            slots.order = (0..batch).collect();
            slots.busy = vec![false; batch];
            slots.held = vec![0; batch];
            slots.used = vec![0.0; batch];
            slots.epoch = vec![0; batch];
            slots.cancelled = vec![false; batch];
            slots.owner = HashMap::new();
            slots.thread = vec![None; batch];
        }
        // Python: `with self.slot_cv: self.ended = False; ...; self.gen += 1` (494-497).
        self.ended.store(false, Ordering::SeqCst);
        self.gen.fetch_add(1, Ordering::SeqCst);
        // Python's `_activate` tail (498-503): the console's figures from now on — a best-effort
        // STATS line; an engine that will not take it is not this call's problem. The first
        // activation (`start`) does not write it yet — that rides with the batched path, whose
        // console figures the STATS line switches on.
        {
            let mut stdin = self.stdin.lock().await;
            let _ = stdin.write_all(b"STATS\n").await;
            let _ = stdin.flush().await;
        }
        Ok(())
    }

    /// Python's `_abort_start` (`process.py:451`): the engine is over — a start that never reached
    /// READY — and the child that never came up is ended (best effort, 5 s) so a retry starts a
    /// fresh one. Python's `self._run.release()` — the run's reader shutdown — lands with the run's
    /// port; this engine's lifetime reader ends when the child's pipe closes.
    async fn abort_start(&self) {
        self.ended.store(true, Ordering::SeqCst);
        let mut child = self.child.lock().await;
        let _ = child.start_kill();
        let _ = tokio::time::timeout(ABORT_START_TIMEOUT, child.wait()).await;
    }

    /// Python's `_restart` (`process.py:665`): close the engine, then try to start it again — a
    /// start that exits before READY is retried `tries` times, `RESTART_RETRY_S` apart, for the
    /// GPU/RAM the dead engine holds to be released. A start error whose program could not be
    /// started at all (the spawn failed — Python's `self.proc is None`) is raised as it is; an
    /// engine still releasing after its exit wait is `EngineStuck`; the last try's error, and an
    /// engine that refused its settings (`SETTINGS_REFUSED_EXIT` — so would a retry), are raised as
    /// they are. The preserved INFO facts — every non-`batch_slots` one ("a solo start omits
    /// batch_slots and a full grant omits the reason for a reduction", `process.py:666`) — are
    /// restored over the new engine's with `setdefault`, exactly as Python's does.
    async fn restart_body(&self, tries: i64) -> Result<(), ServerFailure> {
        // Python: `info = {k: v for k, v in self.info.copy().items()
        //          if not k.startswith("batch_slots")}`.
        let preserved: HashMap<String, String> = self
            .info
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|(key, _)| !key.starts_with("batch_slots"))
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect();
        // Python: `self.starting = True` (prepare() answers 503 meanwhile) and
        // `self.loading, self.load_status = True, {}` — `starting`/`loading` have no seam in this
        // port (the service's own flags answer the 503); the load status reset is the engine's.
        *self.load_status.lock().unwrap_or_else(|e| e.into_inner()) = Map::new();
        // Python: `self.close()` — the engine is over before it starts again; its `EngineStuck`
        // (a child still releasing) is this call's, as Python's propagates out of the `try`.
        self.close_locked().await.map_err(ServerFailure::EngineStuck)?;
        for attempt in 0..tries {
            match self.relaunch().await {
                Ok(()) => {
                    // Python: `for key, value in info.items(): self.info.setdefault(key, value)` —
                    // the preserved facts stand where the new engine states none.
                    let mut info = self.info.lock().unwrap_or_else(|e| e.into_inner());
                    for (key, value) in &preserved {
                        info.entry(key.clone()).or_insert_with(|| value.clone());
                    }
                    return Ok(());
                }
                Err(failure) if failure.proc_none => {
                    // Python: `if self.proc is None: raise` — the program could not be started: a
                    // retry cannot help.
                    return Err(ServerFailure::EngineStartError {
                        message: failure.message,
                        log: self.spawn.log.as_ref().map(|path| path.display().to_string()),
                        shown: false,
                    });
                }
                Err(failure) => {
                    // Python: `self.proc.wait(timeout=60)` — the dead child's exit is waited for,
                    // so the retry does not race the GPU/RAM release.
                    let status = {
                        let mut child = self.child.lock().await;
                        match tokio::time::timeout(EXIT_WAIT_TIMEOUT, child.wait()).await {
                            Ok(Ok(status)) => Some(status),
                            // Python: `except (TimeoutExpired, OSError): pass`, then
                            // `if self.proc.poll() is None: raise EngineStuck(...)`.
                            _ => None,
                        }
                    };
                    let Some(status) = status else {
                        return Err(ServerFailure::EngineStuck(
                            "the engine is still releasing GPU/RAM; retry starting after it exits"
                                .to_string(),
                        ));
                    };
                    let code = py_exit_status(&status);
                    if attempt + 1 == tries || code == crate::errors::SETTINGS_REFUSED_EXIT as i64 {
                        // Python: `if i == tries - 1 or self.proc.returncode ==
                        // SETTINGS_REFUSED_EXIT: raise` — refused its settings: so would a retry.
                        return Err(ServerFailure::EngineStartError {
                            message: failure.message,
                            log: self.spawn.log.as_ref().map(|path| path.display().to_string()),
                            shown: false,
                        });
                    }
                    // Python: the warning, then the wait for the GPU/RAM to be released. Its
                    // `{RESTART_RETRY_S:g}` renders as Rust's Display for the same value
                    // (15.0 prints 15 in both).
                    let retry_s = f64::from_bits(self.restart_retry_s.load(Ordering::SeqCst));
                    println!(
                        "[server] warning: the engine did not start (try {} of {}): {}; retrying in {} s",
                        attempt + 1, tries, failure.message, retry_s
                    );
                    tokio::time::sleep(Duration::from_secs_f64(retry_s)).await;
                }
            }
        }
        // Python: `for i in range(tries)` with `tries == 0` runs no try at all — the engine is
        // closed and nothing is raised.
        Ok(())
    }
}

impl Engine {
    /// The blocking body of [`EngineFacts::generate`], run inside the runtime crossing
    /// [`Engine::block_on_server`] (the wrapper above explains why). Python's
    /// `ProcessEngine.generate` driving `_generate_once`:
    /// bridge one pass to [`generate_once`] over the live engine. The pass's prompt, cap, sampling and
    /// events become the [`SoloRequest`]/[`SoloEngine`] the run reads; the engine's stdin and child are
    /// reached through the synchronous adapters above, and the lifetime reader's stdout channel is
    /// drained into the per-request run's queues by [`feed_run_stdout`].
    fn generate_blocking(
        &self,
        pass: &mut EnginePass<'_>,
        emit: &mut dyn FnMut(SoloYield) -> SoloFlow,
    ) -> Result<(), SoloFailure> {
        // A batched engine multiplexes its requests over one shared run (Python's
        // `yield from self.generate_batched(...)` at process_solo.py:91-94): the control-line
        // semaphore and the slot admission serialise them, so this path does not take the request
        // lock. A solo engine (batch 0) keeps the per-request path below unchanged.
        if self.batch() > 0 {
            return self.generate_batched_blocking(pass, emit);
        }

        // Serialise against the async request path (the OpenAI/Responses handlers) that shares this
        // engine: the engine produces one completion at a time, exactly as `run_request` does.
        let _request_guard = tokio::runtime::Handle::current().block_on(self.request_lock.lock());

        // The per-request run over this engine's stdin and child, with the reader that fills its
        // queues. A fresh run per request means its queues never carry a previous request's lines.
        let mut run = EngineRun::new(false, 0);
        run.attach(
            Box::new(EngineStdin {
                stdin: Arc::clone(&self.stdin),
            }),
            Box::new(EngineChildProc {
                child: Arc::clone(&self.child),
            }),
        );
        let run = Arc::new(run);
        // Fire-and-forget: the reader stops at this request's terminal line (or the engine's EOF) and
        // releases the stdout channel for the next request. Awaiting it here would block on an engine
        // that ended the request without a DONE.
        tokio::runtime::Handle::current()
            .spawn(feed_run_stdout(
                Arc::clone(&self.stdout_rx),
                Arc::clone(&run),
                Arc::clone(&self.console),
            ));

        // The pass's sampling keys rendered into the engine's sampling (Python's `sampling_keys` reads
        // the same request dict); `None` sends no keys.
        let sampling = pass.sampling.map(sampling_from_map);

        // The per-request figures the run folds the reply into (Python's `self.progress`/`self.last`).
        let mut progress = PromptProgress::default();
        let mut last = RunState::default();

        // Python's `_reset_read` at the run's start (`process_solo.py:95-97`): the engine-level
        // progress figures are this run's from now on — a run's figures never carry the previous
        // run's over.
        {
            let mut figs = self.run_figs.lock().unwrap_or_else(|e| e.into_inner());
            figs.progress = None;
            figs.prefill_tok_s_mean = None;
        }

        // A text prompt goes out as GENT and ids as GEN; `generate_once` resolves a text prompt to ids
        // first when the engine takes ids or the prompt carries embeddings.
        let (ids, text) = match &mut pass.prompt {
            PassPrompt::Text(text) => (Vec::new(), Some(&mut **text)),
            PassPrompt::Ids(ids) => (ids.iter().map(|&id| i64::from(id)).collect(), None),
        };

        let request = SoloRequest {
            ids,
            text,
            max_new: pass.cap,
            sampling: sampling.as_ref(),
            embeddings: pass.embeddings,
            progress: &mut progress,
            last: &mut last,
            stamps: pass.stamps.as_deref_mut(),
        };

        // The per-request run is always the engine's current one (there is no restart under a request
        // yet); the death note is the engine's own (empty until the control port records one).
        let is_current = || true;
        let death_note = || self.death_note();
        let engine = SoloEngine {
            run: &run,
            is_current: &is_current,
            death_note: &death_note,
            can_stop: self.can_stop(),
            max_context: self.max_context() as i64,
            silence_s: ENGINE_SILENCE_S,
            text_prompt: self.takes_text_prompt(),
        };

        let outcome = generate_once(&engine, request, pass.cancel, pass.stop_soon, emit);

        // Python's `_parse_done` rebinds `self.last` on every DONE (`process.py:699`), and the
        // engine-level progress figures are the run's (Python's `self.progress`/
        // `self.prefill_tok_s_mean`, and its thread-local `tl.state` — this seam reports the latest
        // run's). Persist them so `last()`/`gen()` and the status reads return real values, stamping
        // the durable rebind generation the service's staleness check compares (`service_finish`'s
        // `before_gen` against `fresh.last_gen`).
        let mut figs = self.run_figs.lock().unwrap_or_else(|e| e.into_inner());
        if last.last_gen > 0 {
            figs.last_gen += 1;
            let mut state = last;
            state.last_gen = figs.last_gen;
            figs.last = Some(state);
        }
        figs.progress = progress.progress;
        figs.prefill_tok_s_mean = progress.prefill_tok_s_mean;
        figs.prompt_state = progress.prompt_progress();
        outcome
    }

    /// The engine's shared batch run (Python's `self._run` on a batched engine): one persistent run
    /// with `batch` slot queues, created on the first batched request and fed by a lifetime reader
    /// for the engine's whole life. [`Engine::generate_batched_blocking`] calls this; a solo engine
    /// never does. The run is created behind `shared_run` so concurrent first requests share it.
    fn batch_run(&self) -> Arc<EngineRun> {
        let mut guard = self.shared_run.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(run) = guard.as_ref() {
            // A run whose lifetime feeder has exited (the engine it fed died) is over: its queues
            // carry the EOF sentinel and nothing feeds them again. `relaunch` swaps the child in
            // behind the same handles, so a fresh run with a fresh feeder is all a restart needs.
            let over = run.state().lock().unwrap_or_else(|e| e.into_inner()).ended;
            if !over {
                return Arc::clone(run);
            }
        }
        let batch = self.batch();
        let mut run = EngineRun::new(false, batch);
        run.attach(
            Box::new(EngineStdin {
                stdin: Arc::clone(&self.stdin),
            }),
            Box::new(EngineChildProc {
                child: Arc::clone(&self.child),
            }),
        );
        let run = Arc::new(run);
        // The lifetime reader task (spawned at start) keeps feeding stdout_rx for the engine's whole
        // life; this persistent feeder drains it into the shared run's queues and does not stop at
        // any one request's terminal line, because one shared run serves many concurrent requests.
        tokio::runtime::Handle::current().spawn(feed_run_batched(
            Arc::clone(&self.stdout_rx),
            Arc::clone(&run),
            Arc::clone(&self.console),
        ));
        *guard = Some(Arc::clone(&run));
        run
    }

    /// The ids the engine ends a reply on (Python's `EngineControl.eos_ids`,
    /// `process_control.py:314`): the `eos_ids` INFO fact, a comma-separated list of integers.
    fn eos_ids(&self) -> Vec<i64> {
        self.info
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get("eos_ids")
            .map(|value| {
                value
                    .split(',')
                    .filter(|part| !part.is_empty())
                    .filter_map(|part| part.parse().ok())
                    .collect()
            })
            .unwrap_or_default()
    }

    /// The batched request path of [`Engine::generate_blocking`] (Python's
    /// `yield from self.generate_batched(...)` at `process_solo.py:91-94`): hand one pass to
    /// [`generate_batched`] over the engine's shared run and slot bookkeeping. The control-line
    /// semaphore and the slot admission serialise the engine's requests, so — unlike the solo path —
    /// this does not take `request_lock`; N concurrent requests each run this and are admitted to a
    /// slot by the batched path's admission loop.
    fn generate_batched_blocking(
        &self,
        pass: &mut EnginePass<'_>,
        emit: &mut dyn FnMut(SoloYield) -> SoloFlow,
    ) -> Result<(), SoloFailure> {
        let run = self.batch_run();

        // Python's `keys = self.sampling_keys(sampling or {})`.
        let no_keys = Sampling::default();
        let sampling = pass.sampling.map(sampling_from_map).unwrap_or(no_keys);
        let keys = sampling_keys(&sampling).unwrap_or_default();
        let eos_ids = self.eos_ids();

        // The per-request figures (Python's `self.progress`/`self.last`), reset like the solo path:
        // the engine-level progress figures are this run's from now on.
        let mut progress = PromptProgress::default();
        let mut last = RunState::default();
        {
            let mut figs = self.run_figs.lock().unwrap_or_else(|e| e.into_inner());
            figs.progress = None;
            figs.prefill_tok_s_mean = None;
        }

        let (ids, text) = match &mut pass.prompt {
            PassPrompt::Text(text) => (Vec::new(), Some(&mut **text)),
            PassPrompt::Ids(ids) => (ids.iter().map(|&id| i64::from(id)).collect(), None),
        };

        let mut request = BatchRequest {
            ids,
            text,
            keys,
            max_new: pass.cap,
            embeddings: pass.embeddings,
            session: pass.session,
            pin_session: pass.pin_session,
            eos_ids,
            progress: &mut progress,
            last: &mut last,
            // The slot stamps (`slot_hint`/`stamp_slot`) are a later slice; the batched path
            // tolerates their absence.
            stamps: None,
        };

        // The engine's answers to the batched path's liveness questions (Python's `self.gen`,
        // `self.alive()`, `self.death_note()`, `self.batch_progress`). A restart swaps the run under
        // the generation check (the EngineControl port), so `is_current` reads true until then.
        let is_current = || true;
        let alive = || run.alive();
        let death_note = || self.death_note();
        let batch_progress = || run.state().lock().unwrap_or_else(|e| e.into_inner()).batch_progress;
        let ctx = BatchCtx {
            run: &run,
            slots: &self.slots,
            slots_cv: &self.slots_cv,
            ctl: &self.ctl,
            prompt_lock: &self.prompt_lock,
            slot_drafts: &self.slot_drafts,
            gen: &self.gen,
            is_current: &is_current,
            alive: &alive,
            death_note: &death_note,
            batch_progress: &batch_progress,
            silence_s: ENGINE_SILENCE_S,
            info: &self.info,
            max_context: self.max_context() as i64,
            run_figs: &self.run_figs,
        };

        let outcome = generate_batched(&ctx, &mut request, pass.cancel, pass.stop_soon, emit);
        // The request borrows `last`/`progress`/the prompt; release them before the figures below
        // rebind `last` (the solo path moves its request into `generate_once`, which drops them).
        drop(request);

        // Persist the run's figures exactly as the solo path does (Python's `_parse_done` rebinds
        // `self.last`, and the engine-level progress figures are the run's).
        let mut figs = self.run_figs.lock().unwrap_or_else(|e| e.into_inner());
        if last.last_gen > 0 {
            figs.last_gen += 1;
            let mut state = last;
            state.last_gen = figs.last_gen;
            figs.last = Some(state);
        }
        figs.progress = progress.progress;
        figs.prefill_tok_s_mean = progress.prefill_tok_s_mean;
        figs.prompt_state = progress.prompt_progress();
        outcome
    }
}

/// The `batch_slots` INFO fact as a slot count — 0 when the engine stated none or it does not
/// parse. Python's `self.batch`, set from the same fact at READY (`process.py:441-448`).
fn batch_from_info(info: &HashMap<String, String>) -> usize {
    info.get("batch_slots")
        .and_then(|slots| slots.parse().ok())
        .unwrap_or(0)
}

/// Spawn `engine_bin --serve <args>` and wait for its READY line.
///
/// `cwd` is the engine's working directory (the config's directory, so relative paths such as the expert
/// profile resolve); `None` inherits the server's. `log` is the engine's log file path
/// (Python's `self.log_path`, `process.py:296`), kept for the `log_path` seam and the start
/// errors; `None` runs the engine without one — its stderr then rides the log ring. The log file
/// itself — the rotation, the stamped writer and the narrator that fills `load_status` — lands
/// with that port. The engine's stderr is piped into `logs` as `eng` (Python's `err_pump` feeding
/// `ProcessEngine.stderr_sink`); its stdout is the protocol channel.
pub async fn start(
    engine_bin: &Path,
    args: &[String],
    cwd: Option<&Path>,
    log: Option<&Path>,
    logs: Arc<crate::logbuf::LogBuffer>,
    env: Option<&BTreeMap<String, String>>,
) -> Result<Engine, String> {
    let Spawned {
        mut child,
        stdin,
        stdout_rx,
    } = spawn_engine(engine_bin, args, cwd, Arc::clone(&logs), env).await?;

    let mut receiver = stdout_rx;
    let (max_context, can_stop, info) = match wait_for_ready(&mut receiver).await {
        Ok(values) => values,
        Err(message) => {
            // Python's `_abort_start(kill=True)` on a start that never reached READY
            // (`process.py:369`): end the child that never came up, so a retry — the first start's
            // or a restart's — starts a fresh one.
            let _ = child.start_kill();
            let _ = tokio::time::timeout(ABORT_START_TIMEOUT, child.wait()).await;
            return Err(message);
        }
    };

    // Python's `_activate` (process.py:476-491): the engine's slot bookkeeping starts from the
    // batch this start-up reported (`self.batch`, process.py:448), on its first generation.
    let batch = batch_from_info(&info);
    Ok(Engine {
        request_lock: Arc::new(Mutex::new(())),
        stdin: Arc::new(Mutex::new(stdin)),
        stdout_rx: Arc::new(Mutex::new(receiver)),
        child: Arc::new(Mutex::new(child)),
        max_context: Arc::new(AtomicU64::new(max_context)),
        can_stop: Arc::new(AtomicBool::new(can_stop)),
        info: Arc::new(std::sync::Mutex::new(info)),
        known_ctx: Arc::new(AtomicU64::new(max_context)),
        spawn: Arc::new(SpawnConfig {
            engine_bin: engine_bin.to_path_buf(),
            args: args.to_vec(),
            cwd: cwd.map(PathBuf::from),
            log: log.map(PathBuf::from),
            env: env.cloned(),
        }),
        logs: Arc::clone(&logs),
        sleep_lock: Arc::new(std::sync::Mutex::new(())),
        asleep: Arc::new(AtomicBool::new(false)),
        parked: Arc::new(std::sync::Mutex::new(None)),
        restore_s: Arc::new(AtomicU64::new(0.0f64.to_bits())),
        silent_note: Arc::new(std::sync::Mutex::new(None)),
        ended: Arc::new(AtomicBool::new(false)),
        unloaded: Arc::new(AtomicBool::new(false)),
        run_figs: Arc::new(std::sync::Mutex::new(RunFigures::default())),
        load_status: Arc::new(std::sync::Mutex::new(Map::new())),
        restart_retry_s: Arc::new(AtomicU64::new(RESTART_RETRY_S.to_bits())),
        gen: Arc::new(AtomicU64::new(1)),
        console: Arc::new(ConsoleLines::new()),
        slots: Arc::new(std::sync::Mutex::new(SlotState::new(batch, 1))),
        slots_cv: Arc::new(Condvar::new()),
        ctl: Arc::new(Ctl::new()),
        prompt_lock: Arc::new(std::sync::Mutex::new(())),
        slot_drafts: Arc::new(std::sync::Mutex::new(HashMap::new())),
        shared_run: Arc::new(std::sync::Mutex::new(None)),
        rt: Arc::new(tokio::runtime::Handle::current()),
    })
}

/// Drain the engine's stderr into the log ring as `eng`, one `logs.add` per line, until the pipe
/// closes. Python's `err_pump` (serve/engine/process.py) feeding `ProcessEngine.stderr_sink`, which
/// server.py sets to `lambda line: logs.add("eng", line)`.
pub fn spawn_stderr_pump<R>(stderr: R, logs: Arc<crate::logbuf::LogBuffer>)
where
    R: tokio::io::AsyncRead + Unpin + Send + 'static,
{
    tokio::spawn(async move {
        // Read bytes and decode lossily, NOT `.lines()`: `.lines()` returns `Err` for a line that
        // is not valid UTF-8, and the old `Err(_) => break` ended the pump for the rest of the
        // engine's life — one stray byte (a partial multi-byte character, binary progress output)
        // lost every stderr line after it. Python launches the engine with `errors="replace"`
        // (serve/engine/process.py), so a bad line is recorded with replacement characters and the
        // pump keeps going.
        let mut reader = BufReader::new(stderr);
        let mut line: Vec<u8> = Vec::new();
        loop {
            line.clear();
            match reader.read_until(b'\n', &mut line).await {
                Ok(0) => break, // EOF: the pipe closed.
                Ok(_) => {
                    // Strip at most one trailing newline sequence, as `.lines()` did.
                    let mut text = String::from_utf8_lossy(&line).into_owned();
                    if text.ends_with('\n') {
                        text.pop();
                        if text.ends_with('\r') {
                            text.pop();
                        }
                    }
                    logs.add("eng", &text);
                }
                Err(_) => break,
            }
        }
    });
}

impl Engine {
    /// Send a GENT payload and return a receiver of the engine's answer.
    ///
    /// The request is serialized behind [`Engine::request_lock`]: while this generation is in flight, other
    /// callers' payloads queue (the engine produces one completion at a time). The receiver yields
    /// [`GenEvent::Token`]s as they arrive, then exactly one [`GenEvent::Done`] or [`GenEvent::Err`].
    /// Dropping the receiver early (a client that left) stops the events but lets the engine finish; the
    /// lock is released as soon as the engine reports DONE or ERR.
    #[allow(dead_code)] // old direct-engine path, replaced by the prepare/run seams; regression tests still exercise it.
    pub fn generate(&self, payload: &str) -> mpsc::UnboundedReceiver<GenEvent> {
        let engine = self.clone();
        let payload = payload.to_string();
        let (sender, receiver) = mpsc::unbounded_channel();
        tokio::spawn(async move {
            run_request(&engine, &payload, sender).await;
        });
        receiver
    }

    /// Ask the engine to end the request in flight (best-effort; a no-op if the engine ignores STOP).
    ///
    /// Takes only the stdin lock, so it reaches the engine even while a generation holds the read loop.
    #[allow(dead_code)] // old direct-engine path, replaced by the prepare/run seams; regression tests still exercise it.
    pub async fn stop(&self) {
        let mut stdin = self.stdin.lock().await;
        let _ = stdin.write_all(STOP_COMMAND.as_bytes()).await;
        let _ = stdin.flush().await;
    }

    /// Ask the engine to end, then leave it to be reaped. Best-effort; used on shutdown.
    #[allow(dead_code)] // staged: the server-exit lifecycle calls this once the handler's shutdown path is wired.
    pub async fn shutdown(&self) {
        {
            let mut stdin = self.stdin.lock().await;
            let _ = stdin.write_all(QUIT_COMMAND.as_bytes()).await;
            let _ = stdin.shutdown().await;
        }
        let mut child = self.child.lock().await;
        let _ = tokio::time::timeout(QUIT_TIMEOUT, child.wait()).await;
    }
}

// ---------------------------------------------------------------------------
// The vision encoder's view of the engine (the IO half of `p4-engine-control`).
//
// Python's `EngineVision` calls `self.engine.encode_images` / `encode_video` on the `ProcessEngine`, and
// `Vision` reaches that encoder through the `VisionEngine` seam (`crate::vision`). This is the production
// implementation of that seam over the async `Engine`: write one `ENC`/`ENCM`/`ENCV` command and collect the
// engine's reply — the IO shell of `EngineControl._encode` (`process_control.py`).
//
// The `VisionEngine` trait is synchronous (its caller, `Vision::encode_pinned_batch`, is), while the engine's
// pipes are tokio-async, so each encode drives exactly one `block_on` around an async `encode_async`; the reply
// loop mirrors `engine_control::collect_encode_replies` and shares its `classify_encode_line`. The batch-slot
// control turn (`_take_control`), the `ended`/`silent_note` state on `_retire` and the cgroup `suspend` dance
// land with the code that owns them (`p4-engine-slots`, the wider `EngineControl` port, `suspend.py`).
//
// Nothing boxes an `Engine` as a `dyn VisionEngine` until the service pipeline wires `Vision` to the handler
// (`p4-router-service` / `p4-handler`), so this seam is not reachable yet; `Handle::current` assumes the caller
// runs on a runtime worker, which the async handler does.
// ---------------------------------------------------------------------------

#[allow(dead_code)] // TODO(p4-router-service): the handler attaches the engine to `Vision`.
impl Engine {
    /// Whether the engine process is still running (Python's `Engine.alive`).
    pub async fn alive(&self) -> bool {
        matches!(self.child.lock().await.try_wait(), Ok(None))
    }

    /// One control line to the engine (Python's `EngineControl._send`): the whole line plus its newline in
    /// one write. A broken pipe here is the engine being gone.
    async fn send_command(&self, text: &str) -> Result<(), String> {
        let mut stdin = self.stdin.lock().await;
        let payload = format!("{text}\n");
        if let Err(error) = stdin.write_all(payload.as_bytes()).await {
            return Err(format!("could not write the command to the engine: {error}"));
        }
        if let Err(error) = stdin.flush().await {
            return Err(format!("could not flush the engine pipe: {error}"));
        }
        Ok(())
    }

    /// Retire a wedged engine (Python's `EngineControl._retire`, `process_control.py:444`): the
    /// engine is over, and a live child that carries no death note yet takes this reason as it —
    /// retirement is the cause. The child is ended now, so a late reply cannot leave the command
    /// stream half-read.
    async fn retire(&self, why: &str) {
        self.ended.store(true, Ordering::SeqCst);
        let mut child = self.child.lock().await;
        if matches!(child.try_wait(), Ok(None)) {
            // Python: `not self.silent_note` — a death note already recorded stands.
            let mut note = self.silent_note.lock().unwrap_or_else(|e| e.into_inner());
            if note.is_none() {
                *note = Some(format!("{why}; the engine was retired"));
            }
            let _ = child.start_kill();
            let _ = tokio::time::timeout(QUIT_TIMEOUT, child.wait()).await;
        }
    }

    /// The child's PID without the runtime crossing the sync `pid()` carries — for the lifecycle
    /// exchanges that already run inside a `block_on`.
    async fn child_pid(&self) -> Option<u32> {
        self.child.lock().await.id()
    }

    /// One signal to the child (Python's `proc.terminate()` / `proc.kill()`). A child already gone
    /// reads the signal as a no-op, as Python's `except OSError: pass` guard does.
    async fn signal_child(&self, signal: libc::c_int) {
        if let Some(pid) = self.child.lock().await.id() {
            unsafe { libc::kill(pid as i32, signal) };
        }
    }

    /// Wait up to `budget` for the child to exit; the result is Python's `proc.poll() is not None`
    /// after the wait — true when the child exited (or had).
    async fn wait_exited(&self, budget: Duration) -> bool {
        let mut child = self.child.lock().await;
        match tokio::time::timeout(budget, child.wait()).await {
            Ok(_) => true,
            Err(_) => false,
        }
    }

    /// Python's `Engine._close` under the sleep lock (`process.py:875`): end the engine — QUIT,
    /// then terminate, then kill, 20 s each (Python's `QUIT_S`; its `QUIT_DISK_S` variant waits on
    /// the engine's arguments, which this engine does not retain yet) — and `EngineStuck` if it
    /// still runs. Runs inside the caller's runtime crossing, so every child exchange here is
    /// plain async — no nested crossing.
    async fn close_locked(&self) -> Result<(), String> {
        // Python: `proc = self.proc; if proc is None: return` — an engine already closed (its
        // `ended` flag stands in for Python's cleared `proc`) has no child left to end.
        if self.ended.load(Ordering::SeqCst) {
            return Ok(());
        }
        // Python: `if self.asleep: self.asleep = False;
        //          if suspend.resume(proc.pid) is not None: proc.kill(); proc.wait(20)` — its GPU
        // state back first: QUIT runs CUDA calls, and an engine that cannot be restored cannot
        // answer QUIT either, so it is killed where it sleeps (best effort, as Python's).
        if self.asleep.swap(false, Ordering::SeqCst)
            && suspend::resume(self.child_pid().await.unwrap_or(0) as i32).is_some()
        {
            self.signal_child(libc::SIGKILL).await;
            let _ = self.wait_exited(QUIT_TIMEOUT).await;
        }
        // Python: `exited = proc.poll() is not None` — an engine that already ended skips the QUIT.
        if !matches!(self.child.lock().await.try_wait(), Ok(None)) {
            self.ended.store(true, Ordering::SeqCst);
            return Ok(());
        }
        // Python: `with wlock: stdin.write("QUIT\n"); stdin.flush(); stdin.close()`, then
        // `proc.wait(timeout=self.quit_s)` — the engine must see EOF before shutdown. A pipe that
        // will not take the QUIT is the engine being gone: the except path terminates it.
        let pipe_broke = {
            let mut stdin = self.stdin.lock().await;
            stdin.write_all(QUIT_COMMAND.as_bytes()).await.is_err()
                || stdin.flush().await.is_err()
                || stdin.shutdown().await.is_err()
        };
        // Python: `except (OSError, ValueError, TimeoutExpired): proc.terminate();
        //         proc.wait(timeout=20)` — an engine that ignores QUIT is terminated first;
        // kill is the last resort.
        if pipe_broke || !self.wait_exited(QUIT_TIMEOUT).await {
            self.signal_child(libc::SIGTERM).await;
            // Python: the terminate wait can time out too — the outer except then kills.
            if !self.wait_exited(QUIT_TIMEOUT).await {
                // Python: `except (TimeoutExpired, OSError): proc.kill(); proc.wait(20)` — the
                // last resort, and best effort: a child still unreleasable is not this call's.
                self.signal_child(libc::SIGKILL).await;
                let _ = self.wait_exited(QUIT_TIMEOUT).await;
            }
        }
        // Python: `finally: ... if exited: self._run.release(stdin_closed); self.proc = None;
        //          self.ended = True; progress/last/conversation reset`. The run's queues and the
        // progress figures land with the line routing and the live progress reads; `proc = None`
        // is this engine's `ended` flag — a closed engine answers no further command.
        let exited = !matches!(self.child.lock().await.try_wait(), Ok(None));
        if exited {
            self.ended.store(true, Ordering::SeqCst);
        }
        // Python: `if not exited and self.proc is proc:
        //          raise EngineStuck("the engine is still releasing GPU/RAM; ...")`.
        if !exited {
            return Err(
                "the engine is still releasing GPU/RAM; retry unloading after it exits".to_string()
            );
        }
        Ok(())
    }

    /// One `ENC`/`ENCM`/`ENCV` round trip (the IO shell of Python's `EngineControl._encode`): the alive check,
    /// the one command write, then the reply loop over the engine's output.
    async fn encode_async(
        &self,
        command: &str,
        replies: usize,
        what: &str,
        timeout: f64,
    ) -> EncodeOutcome {
        // Python: `if not self.alive(): raise EngineDied("the engine is not running")`.
        if !self.alive().await {
            return EncodeOutcome::Died("the engine is not running".to_string());
        }
        // A broken pipe on the write is the engine being gone; `_encode` lets it through without retiring —
        // only the reply loop's timeouts retire the child.
        if let Err(error) = self.send_command(command).await {
            return EncodeOutcome::Died(error);
        }
        let deadline = monotonic_secs() + timeout;
        let mut got: Vec<String> = Vec::with_capacity(replies);
        // This encode owns the reply stream for its whole duration, as a request's read loop does.
        let mut stdout_rx = self.stdout_rx.lock().await;
        while got.len() < replies {
            let wait = (deadline - monotonic_secs()).max(ENC_WAIT_FLOOR_S);
            let line = match tokio::time::timeout(Duration::from_secs_f64(wait), stdout_rx.recv())
                .await
            {
                Ok(Some(EngineLine::Other(text))) => text,
                Ok(Some(EngineLine::Eof)) | Ok(None) => {
                    return EncodeOutcome::Died("the engine ended".to_string());
                }
                // INFO/READY/VIDEO are start-up lines; they do not appear mid-encode.
                Ok(Some(_)) => continue,
                Err(_) => {
                    self.retire(&format!("the {what} command timed out")).await;
                    return EncodeOutcome::Died(format!(
                        "the engine did not answer the {what} command"
                    ));
                }
            };
            match classify_encode_line(&line) {
                EncodeLine::Refusal(reason) => {
                    return EncodeOutcome::Refused(format!("the {what} could not be read: {reason}"));
                }
                EncodeLine::Answer(payload) => got.push(format!("OK {payload}")),
                EncodeLine::Noise => {
                    if monotonic_secs() > deadline {
                        self.retire(&format!("the {what} command timed out")).await;
                        return EncodeOutcome::Died(format!(
                            "the engine did not answer the {what} command"
                        ));
                    }
                }
            }
        }
        EncodeOutcome::Replied(got)
    }
}

impl VisionEngine for Engine {
    fn encode_images(
        &mut self,
        jobs: &[(PathBuf, PathBuf)],
        register: bool,
    ) -> Result<Vec<String>, String> {
        let command = encode_images_command(jobs, register)?;
        let outcome = tokio::runtime::Handle::current()
            .block_on(self.encode_async(&command, jobs.len(), "image", ENC_TIMEOUT_S));
        match outcome {
            EncodeOutcome::Replied(lines) => Ok(lines),
            EncodeOutcome::Refused(message) | EncodeOutcome::Died(message) => Err(message),
        }
    }

    fn encode_video(&mut self, video: &Path, out: &Path, words: &str) -> Result<String, String> {
        let command = encode_video_command(video, out, words)?;
        let outcome = tokio::runtime::Handle::current()
            .block_on(self.encode_async(&command, 1, "video", ENC_TIMEOUT_S));
        match outcome {
            EncodeOutcome::Replied(mut lines) => lines
                .pop()
                .ok_or_else(|| "the engine answered no video".to_string()),
            EncodeOutcome::Refused(message) | EncodeOutcome::Died(message) => Err(message),
        }
    }

    /// Whether the engine registers media handles, its `info["media_cache"] == 1` (Python's
    /// `EngineVision.registers_media`). The INFO facts arrive as strings here, so the value is compared
    /// numerically, matching Python's `info_facts`, which stores integers as integers.
    fn registers_media(&self) -> bool {
        self.info
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get("media_cache")
            .and_then(|value| value.parse::<i64>().ok())
            == Some(1)
    }

    /// The engine's video capability from its start lines (Python's `EngineVision.video_state`).
    fn video_state(&self) -> Option<String> {
        self.info
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get("video")
            .cloned()
    }
}

/// Drive one request: write the payload, then read the engine's lines until it reports DONE or ERR.
///
/// Holds [`Engine::request_lock`] for the whole exchange, which is what serializes concurrent requests.
/// stdin is locked only for the brief payload write, so [`Engine::stop`] and shutdown stay reachable while
/// the read loop runs. The sender is the request's event channel; a send failure means the handler went
/// away (the client left), and the exchange ends without touching the engine further.
#[allow(dead_code)] // old direct-engine path, replaced by the prepare/run seams; regression tests still exercise it.
async fn run_request(engine: &Engine, payload: &str, sender: mpsc::UnboundedSender<GenEvent>) {
    let _request_guard = engine.request_lock.lock().await;

    {
        let mut stdin = engine.stdin.lock().await;
        if let Err(error) = stdin.write_all(payload.as_bytes()).await {
            let _ = sender.send(GenEvent::Err(format!(
                "could not write the request to the engine: {error}"
            )));
            return;
        }
        if let Err(error) = stdin.flush().await {
            let _ = sender.send(GenEvent::Err(format!(
                "could not flush the engine pipe: {error}"
            )));
            return;
        }
    }

    // A batched engine gives its stdout a single owner: `feed_run_batched` (spawned by `batch_run`)
    // locks `stdout_rx` for the engine's whole life and routes every line into the shared run's
    // queues — the control lines into the run's `lines` queue. This request reads its reply off that
    // queue instead of `stdout_rx`; it holds `request_lock` for the whole exchange, so it is the only
    // reader on the shared queue, exactly as a solo request is the only reader on stdout. A solo
    // engine (no batch slots) has no lifetime reader, so it reads `stdout_rx` directly, below.
    if engine.batch() > 0 {
        let run = engine.batch_run();
        let lines = Arc::clone(run.lines());
        let engine = engine.clone();
        // The run's queue is a blocking Condvar queue (Python's `queue.Queue`): read it on this
        // worker, declared blocking, the way the service pipeline's blocking bridge does. The
        // lifetime reader wakes a blocked `get` the moment it routes the reply in.
        tokio::task::block_in_place(move || {
            // Set once the client leaves mid-generation: STOP the engine and drain it to DONE instead
            // of abandoning the generation (Python's `gen.close()`), so the next request does not have
            // to wait for the tokens nobody is reading anymore.
            let mut client_gone = false;
            loop {
                match lines.get() {
                    QueueItem::Line(line) => {
                        if let Some(token) = line.strip_prefix(TOKEN_PREFIX) {
                            match token.trim().parse::<u32>() {
                                Ok(id) => {
                                    if client_gone {
                                        continue; // draining an abandoned generation: drop the token
                                    }
                                    if sender.send(GenEvent::Token(id)).is_err() {
                                        // The client left mid-generation. Mirror Python's `gen.close()`:
                                        // STOP the engine and drain it to DONE before releasing the
                                        // locks, so the next request does not wait for the abandoned
                                        // generation.
                                        client_gone = true;
                                        tokio::runtime::Handle::current().block_on(engine.stop());
                                    }
                                }
                                Err(_) => {
                                    let _ = sender
                                        .send(GenEvent::Err(format!("malformed token line: {line}")));
                                    return;
                                }
                            }
                        } else if line == DONE_KEYWORD || line.starts_with(&format!("{DONE_KEYWORD} ")) {
                            let _ = sender.send(GenEvent::Done(parse_done(&line)));
                            return;
                        } else if let Some(message) = line.strip_prefix(ERR_KEYWORD) {
                            let _ = sender.send(GenEvent::Err(message.trim().to_string()));
                            return;
                        }
                        // `PT`/`PP`/`PL`/`RESUME`/`P` lines carry progress and cache figures that M1
                        // does not use yet.
                    }
                    // The wake sentinel carries no line: re-check and keep waiting.
                    QueueItem::Wake => continue,
                    QueueItem::Eof => {
                        let _ = sender.send(GenEvent::Err(
                            "the engine closed its output mid-request".to_string(),
                        ));
                        return;
                    }
                }
            }
        });
        return;
    }

    // A solo engine: no lifetime reader, so this request reads the engine's stdout directly.
    // This request already holds `request_lock`, so nothing else reads the engine's stdout.
    let mut stdout_rx = engine.stdout_rx.lock().await;
    // Set once the client leaves mid-generation: STOP the engine and drain it to DONE instead of
    // abandoning the generation (Python's `gen.close()`), so the next request does not have to
    // wait for the tokens nobody is reading anymore.
    let mut client_gone = false;
    loop {
        let line = match stdout_rx.recv().await {
            Some(EngineLine::Other(text)) => text,
            Some(EngineLine::Eof) | None => {
                let _ = sender.send(GenEvent::Err(
                    "the engine closed its output mid-request".to_string(),
                ));
                return;
            }
            // INFO/READY/VIDEO do not appear mid-request; ignore anything stray rather than fail.
            Some(_) => continue,
        };

        if let Some(token) = line.strip_prefix(TOKEN_PREFIX) {
            match token.trim().parse::<u32>() {
                Ok(id) => {
                    if client_gone {
                        continue; // draining an abandoned generation: drop the token
                    }
                    if sender.send(GenEvent::Token(id)).is_err() {
                        // The client left mid-generation. Mirror Python's `gen.close()`: STOP the
                        // engine and drain it to DONE before releasing the locks, so the next
                        // request does not wait for the abandoned generation.
                        client_gone = true;
                        engine.stop().await;
                    }
                }
                Err(_) => {
                    let _ = sender.send(GenEvent::Err(format!("malformed token line: {line}")));
                    return;
                }
            }
        } else if line == DONE_KEYWORD || line.starts_with(&format!("{DONE_KEYWORD} ")) {
            let _ = sender.send(GenEvent::Done(parse_done(&line)));
            return;
        } else if let Some(message) = line.strip_prefix(ERR_KEYWORD) {
            let _ = sender.send(GenEvent::Err(message.trim().to_string()));
            return;
        }
        // `PT`/`PP`/`PL`/`RESUME`/`P` lines carry progress and cache figures that M1 does not use yet.
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fact(key: &str, value: &str) -> (String, String) {
        (key.to_string(), value.to_string())
    }

    #[test]
    fn parse_line_classifies_info_facts() {
        assert_eq!(
            parse_line("INFO batch_slots=4 kv_room=123"),
            EngineLine::Info(vec![fact("batch_slots", "4"), fact("kv_room", "123")])
        );
    }

    #[test]
    fn parse_line_reads_ready_with_and_without_the_stop_token() {
        assert_eq!(
            parse_line("READY 262144 stop"),
            EngineLine::Ready {
                context: 262144,
                can_stop: true
            }
        );
        assert_eq!(
            parse_line("READY 131072"),
            EngineLine::Ready {
                context: 131072,
                can_stop: false
            }
        );
    }

    #[test]
    fn parse_line_reads_video_and_passes_other_lines_through() {
        assert_eq!(parse_line("VIDEO present"), EngineLine::Video("present".to_string()));
        assert_eq!(parse_line("T 42"), EngineLine::Other("T 42".to_string()));
    }

    #[tokio::test]
    async fn wait_for_ready_collects_facts_then_reports_ready() {
        let (sender, mut receiver) = mpsc::channel::<EngineLine>(8);
        sender
            .send(EngineLine::Info(vec![fact("batch_slots", "4")]))
            .await
            .unwrap();
        sender.send(EngineLine::Video("present".to_string())).await.unwrap();
        sender
            .send(EngineLine::Ready {
                context: 262144,
                can_stop: true,
            })
            .await
            .unwrap();

        let (context, can_stop, info) = wait_for_ready(&mut receiver).await.unwrap();
        assert_eq!(context, 262144);
        assert!(can_stop);
        assert_eq!(info.get("batch_slots").map(String::as_str), Some("4"));
        assert_eq!(info.get("video").map(String::as_str), Some("present"));
    }

    #[tokio::test]
    async fn wait_for_ready_rejects_a_zero_context() {
        let (sender, mut receiver) = mpsc::channel::<EngineLine>(8);
        sender
            .send(EngineLine::Ready {
                context: 0,
                can_stop: false,
            })
            .await
            .unwrap();
        assert!(wait_for_ready(&mut receiver).await.is_err());
    }

    #[tokio::test]
    async fn wait_for_ready_fails_when_the_engine_exits_first() {
        let (sender, mut receiver) = mpsc::channel::<EngineLine>(8);
        sender.send(EngineLine::Eof).await.unwrap();
        assert!(wait_for_ready(&mut receiver).await.is_err());
    }

    // -- Review fixes: ending the engine from async code, and a shared run that outlives its engine --

    /// A `sleep` child behind the same handle the production engine's `EngineChildProc` uses.
    fn sleeper_proc() -> EngineChildProc {
        let child = Command::new("sleep")
            .arg("30")
            .spawn()
            .expect("spawn a sleep to stand in for the engine");
        EngineChildProc {
            child: Arc::new(Mutex::new(child)),
        }
    }

    /// Waits (bounded) until the child has exited, locking it only for the instant of each poll so a
    /// pending kill task can take the lock in between.
    async fn child_exits(proc: &EngineChildProc) -> bool {
        for _ in 0..200 {
            if proc.child.lock().await.try_wait().expect("poll the child").is_some() {
                return true;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        false
    }

    /// The feeders end a wedged engine from async tasks. `terminate` used to `Handle::block_on`,
    /// which panics inside a runtime ("cannot start a runtime from within a runtime").
    #[tokio::test]
    async fn terminating_the_child_from_an_async_task_does_not_panic() {
        let proc = sleeper_proc();
        proc.terminate();
        assert!(child_exits(&proc).await, "the child was ended");
    }

    /// A held child lock (a `wait` in flight) must not make `terminate` block or panic: the kill
    /// lands as soon as the lock frees.
    #[tokio::test]
    async fn terminating_a_child_whose_lock_is_held_kills_it_once_free() {
        let proc = sleeper_proc();
        let held = proc.child.lock().await;
        proc.terminate(); // returns at once even though the lock is taken
        drop(held);
        assert!(child_exits(&proc).await, "the deferred kill landed");
    }

    /// A batched engine's shared run dies with the engine's stdout (its feeder exits on EOF and the
    /// run is marked ended). After a restart the next request must get a fresh run with a live
    /// feeder, not the dead one, whose queues would only ever hand back EOF.
    #[tokio::test]
    async fn a_batched_engine_builds_a_fresh_shared_run_after_its_feeder_ended() {
        let info = HashMap::from([("batch_slots".to_string(), "2".to_string())]);
        let (engine, sender) = engine_with(info).await;
        let first = engine.batch_run();
        assert!(
            Arc::ptr_eq(&first, &engine.batch_run()),
            "a live run is shared, not rebuilt"
        );

        sender.send(EngineLine::Eof).await.unwrap(); // the engine's stdout closes
        for _ in 0..200 {
            if first.state().lock().unwrap().ended {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(first.state().lock().unwrap().ended, "the feeder marked its run over");

        let fresh = engine.batch_run();
        assert!(!Arc::ptr_eq(&first, &fresh), "a dead run is replaced");
        assert!(!fresh.state().lock().unwrap().ended);
    }

    // -- The vision encoder's view of the engine (p4-engine-control's IO half) --

    /// An `Engine` standing in for a real one: a `sleep` child to own the stdin/child handles and keep
    /// `alive` true, and a channel the test feeds the encoder's replies through. The sender is handed
    /// back so the test keeps the channel open while the encode reads it.
    async fn engine_with(info: HashMap<String, String>) -> (Engine, mpsc::Sender<EngineLine>) {
        let mut child = Command::new("sleep")
            .arg("30")
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .spawn()
            .expect("spawn a sleep to stand in for the engine");
        let stdin = child.stdin.take().expect("the sleep's stdin");
        let (sender, receiver) = mpsc::channel::<EngineLine>(8);
        let batch = batch_from_info(&info);
        let engine = Engine {
            request_lock: Arc::new(Mutex::new(())),
            stdin: Arc::new(Mutex::new(stdin)),
            stdout_rx: Arc::new(Mutex::new(receiver)),
            child: Arc::new(Mutex::new(child)),
            max_context: Arc::new(AtomicU64::new(0)),
            can_stop: Arc::new(AtomicBool::new(false)),
            info: Arc::new(std::sync::Mutex::new(info)),
            known_ctx: Arc::new(AtomicU64::new(0)),
            spawn: Arc::new(SpawnConfig {
                engine_bin: PathBuf::from("sleep"),
                args: Vec::new(),
                cwd: None,
                log: None,
                env: None,
            }),
            logs: Arc::new(crate::logbuf::LogBuffer::new()),
            sleep_lock: Arc::new(std::sync::Mutex::new(())),
            asleep: Arc::new(AtomicBool::new(false)),
            parked: Arc::new(std::sync::Mutex::new(None)),
            restore_s: Arc::new(AtomicU64::new(0.0f64.to_bits())),
            silent_note: Arc::new(std::sync::Mutex::new(None)),
            ended: Arc::new(AtomicBool::new(false)),
            unloaded: Arc::new(AtomicBool::new(false)),
            run_figs: Arc::new(std::sync::Mutex::new(RunFigures::default())),
            load_status: Arc::new(std::sync::Mutex::new(Map::new())),
            restart_retry_s: Arc::new(AtomicU64::new(RESTART_RETRY_S.to_bits())),
            gen: Arc::new(AtomicU64::new(1)),
            console: Arc::new(ConsoleLines::new()),
            slots: Arc::new(std::sync::Mutex::new(SlotState::new(batch, 1))),
            slots_cv: Arc::new(Condvar::new()),
            ctl: Arc::new(Ctl::new()),
            prompt_lock: Arc::new(std::sync::Mutex::new(())),
            slot_drafts: Arc::new(std::sync::Mutex::new(HashMap::new())),
            shared_run: Arc::new(std::sync::Mutex::new(None)),
            rt: Arc::new(tokio::runtime::Handle::current()),
        };
        (engine, sender)
    }

    /// The engine's stderr feed: every line the engine writes to stderr lands in the ring as `eng`,
    /// and the pump ends when the pipe closes. Python's `err_pump` + `ProcessEngine.stderr_sink`.
    #[tokio::test]
    async fn the_engine_stderr_pump_feeds_the_ring_as_eng() {
        let logs = Arc::new(crate::logbuf::LogBuffer::new());
        let (mut writer, reader) = tokio::io::duplex(64);
        spawn_stderr_pump(reader, logs.clone());
        writer.write_all(b"loading weights\nready to decode\n").await.unwrap();
        drop(writer); // closing the pipe ends the pump
        let mut last = 0;
        for _ in 0..200 {
            last = logs.since(0, 10).1;
            if last == 2 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(last, 2);
        let (lines, _) = logs.since(0, 10);
        assert_eq!(lines[0].src, "eng");
        assert_eq!(lines[0].msg, "loading weights");
        assert_eq!(lines[1].msg, "ready to decode");
    }

    /// A line that is not valid UTF-8 must not kill the stderr pump: the bad line is recorded with
    /// replacement characters — Python launches the engine with `errors="replace"`
    /// (serve/engine/process.py's `popen(..., errors="replace")`) — and later lines still reach the
    /// ring. Review item 17: `.lines()` returned `Err` on a non-UTF-8 line and the `Err(_) => break`
    /// ended the pump for the rest of the engine's life, so one stray byte (a partial multi-byte
    /// character, binary progress output) lost every stderr line after it.
    #[tokio::test]
    async fn a_line_of_invalid_utf8_does_not_kill_the_stderr_pump() {
        let logs = Arc::new(crate::logbuf::LogBuffer::new());
        let (mut writer, reader) = tokio::io::duplex(64);
        spawn_stderr_pump(reader, logs.clone());
        // A valid line, then a line with invalid UTF-8 bytes (0xFF and 0xFE are not valid UTF-8
        // start bytes), then another valid line. The pump must deliver all three.
        writer.write_all(b"before\n\xff\xfe bad\nafter\n").await.unwrap();
        drop(writer); // closing the pipe ends the pump
        let mut last = 0;
        for _ in 0..200 {
            last = logs.since(0, 10).1;
            if last == 3 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(last, 3, "the pump died on the invalid-UTF-8 line");
        let (lines, _) = logs.since(0, 10);
        assert_eq!(lines[0].msg, "before");
        assert!(
            lines[1].msg.contains('\u{fffd}'),
            "the bad line should be recorded with replacement characters, got {:?}",
            lines[1].msg
        );
        assert_eq!(lines[2].msg, "after", "the line after the bad one must survive");
    }

    /// The production engine seam: the facts the resident `Engine` states. `ServiceCore` reads them
    /// through `EngineFacts` (Python's `getattr(engine, ...)` reads); `known_ctx` is `max_context`
    /// (serve/engine/process.py sets `self.known_ctx = self.max_context`), and `batch`/`info` come
    /// from the engine's start-up facts. An engine that states no `batch_slots` reports no slots.
    #[tokio::test]
    async fn the_engine_reports_its_facts_through_the_service_seam() {
        let stand_in = |max_context: u64, info: HashMap<String, String>| -> Engine {
            let mut child = Command::new("sleep")
                .arg("30")
                .stdin(std::process::Stdio::piped())
                .stdout(std::process::Stdio::piped())
                .spawn()
                .expect("spawn a sleep to stand in for the engine");
            let stdin = child.stdin.take().expect("the sleep's stdin");
            let (_sender, receiver) = mpsc::channel::<EngineLine>(8);
            let batch = batch_from_info(&info);
            Engine {
                request_lock: Arc::new(Mutex::new(())),
                stdin: Arc::new(Mutex::new(stdin)),
                stdout_rx: Arc::new(Mutex::new(receiver)),
                child: Arc::new(Mutex::new(child)),
                max_context: Arc::new(AtomicU64::new(max_context)),
                can_stop: Arc::new(AtomicBool::new(false)),
                info: Arc::new(std::sync::Mutex::new(info)),
                known_ctx: Arc::new(AtomicU64::new(max_context)),
                spawn: Arc::new(SpawnConfig {
                    engine_bin: PathBuf::from("sleep"),
                    args: Vec::new(),
                    cwd: None,
                    log: None,
                    env: None,
                }),
                logs: Arc::new(crate::logbuf::LogBuffer::new()),
                sleep_lock: Arc::new(std::sync::Mutex::new(())),
                asleep: Arc::new(AtomicBool::new(false)),
                parked: Arc::new(std::sync::Mutex::new(None)),
                restore_s: Arc::new(AtomicU64::new(0.0f64.to_bits())),
                silent_note: Arc::new(std::sync::Mutex::new(None)),
                ended: Arc::new(AtomicBool::new(false)),
                unloaded: Arc::new(AtomicBool::new(false)),
                run_figs: Arc::new(std::sync::Mutex::new(RunFigures::default())),
                load_status: Arc::new(std::sync::Mutex::new(Map::new())),
                restart_retry_s: Arc::new(AtomicU64::new(RESTART_RETRY_S.to_bits())),
                gen: Arc::new(AtomicU64::new(1)),
                console: Arc::new(ConsoleLines::new()),
                slots: Arc::new(std::sync::Mutex::new(SlotState::new(batch, 1))),
                slots_cv: Arc::new(Condvar::new()),
                ctl: Arc::new(Ctl::new()),
                prompt_lock: Arc::new(std::sync::Mutex::new(())),
                slot_drafts: Arc::new(std::sync::Mutex::new(HashMap::new())),
                shared_run: Arc::new(std::sync::Mutex::new(None)),
                rt: Arc::new(tokio::runtime::Handle::current()),
            }
        };

        let engine = stand_in(
            4096,
            HashMap::from([
                ("batch_slots".to_string(), "4".to_string()),
                ("eos_ids".to_string(), "1,2,3".to_string()),
            ]),
        );
        let seam: &dyn EngineFacts = &engine;
        assert_eq!(seam.max_context(), 4096);
        assert_eq!(seam.known_ctx(), 4096); // process.py: known_ctx = max_context
        assert_eq!(seam.batch(), 4); // the batch_slots INFO fact
        let info = seam.info().expect("the engine always carries an info dict");
        assert_eq!(info.get("batch_slots").and_then(Value::as_str), Some("4"));
        assert_eq!(info.get("eos_ids").and_then(Value::as_str), Some("1,2,3"));

        let bare = stand_in(2048, HashMap::new());
        let seam: &dyn EngineFacts = &bare;
        assert_eq!(seam.max_context(), 2048);
        assert_eq!(seam.known_ctx(), 2048);
        assert_eq!(seam.batch(), 0);
        assert_eq!(seam.info().expect("an info dict").len(), 0);
    }

    /// The telemetry sampler's and the VRAM worker's threads are bare — they carry no tokio runtime
    /// context. `alive` is the seam they reach through `loaded`, so it must answer from them: it
    /// blocks on the runtime `start` captured, not on a worker it does not have. The bug this stands
    /// against — `alive` calling `Handle::current()` on such a thread — panicked and poisoned the
    /// service's core mutex, turning every later request into a 500.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn alive_answers_from_a_thread_that_carries_no_runtime() {
        let engine = engine_with(HashMap::new()).await.0;
        // A thread that is none of the runtime's workers — exactly the telemetry sampler's position.
        let probe = std::thread::spawn(move || EngineFacts::alive(&engine));
        assert_eq!(probe.join().expect("the probe thread returns"), Some(true));
    }

    /// The same crossing for the engine's control commands. The VRAM worker's thread is bare, and it
    /// reaches `control_command` through `apply_vram`; `block_in_place` and `Handle::current()` both
    /// panic off a runtime worker, which poisoned the service's core mutex and took every later
    /// request with it. The engine answers the command, figures and all.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_control_command_answers_from_a_thread_that_carries_no_runtime() {
        let (engine, sender) = engine_with(HashMap::new()).await;
        // A solo engine reads its reply off the stdout channel directly, so the answer is queued here
        // for the worker to collect.
        sender
            .send(EngineLine::Other("VRAM vram_free_mib=4096".to_string()))
            .await
            .unwrap();
        let probe = std::thread::spawn(move || EngineFacts::vram(&engine, Some(2048)));
        let reply = probe
            .join()
            .expect("the worker thread returns rather than panicking")
            .expect("the engine answers the VRAM command");
        assert_eq!(
            reply.get("vram_free_mib").and_then(Value::as_i64),
            Some(4096)
        );
    }

    /// The same crossing for `pid`, which the sleep's RAM check and `held_mib` read from a thread the
    /// server did not spawn as a runtime worker.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn pid_answers_from_a_thread_that_carries_no_runtime() {
        let engine = engine_with(HashMap::new()).await.0;
        let probe = std::thread::spawn(move || EngineFacts::pid(&engine));
        assert!(
            probe.join().expect("the probe thread returns").is_some(),
            "a running engine has a pid"
        );
    }

    /// The same crossing for the generate bridge. `generate_blocking` reaches the engine's pipes
    /// through `Handle::current()` of its own accord, so a bare thread has to carry the runtime's
    /// context for those calls to resolve — entering it is what [`Engine::block_on_server`] does.
    /// Without that, the bridge panics on the caller's thread instead of serving the tokens.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_generate_bridge_serves_tokens_from_a_thread_that_carries_no_runtime() {
        let double = engine_double();
        let engine = start(&double, &[], None, None, Arc::new(crate::logbuf::LogBuffer::new()), None)
            .await
            .expect("the engine double starts and reports READY");

        // The thread that is none of the runtime's workers, exactly the VRAM worker's position. The
        // pass is built inside it: `EnginePass`'s text variant carries a `&mut PromptText`, whose
        // boxed tokenizer is not `Send`, so the pass cannot cross the thread boundary itself.
        let probe = {
            let engine = engine.clone();
            std::thread::spawn(move || {
                let cancel = Arc::new(crate::engine_control::WakeEvent::new());
                let ids = [1u32, 2, 3];
                let mut pass = EnginePass {
                    prompt: PassPrompt::Ids(&ids),
                    cap: 8,
                    sampling: None,
                    cancel: &cancel,
                    stop_soon: None,
                    embeddings: None,
                    session: None,
                    stamps: None,
                    pin_session: false,
                };
                let mut tokens: Vec<i64> = Vec::new();
                let mut emit = |item: SoloYield| -> SoloFlow {
                    if let SoloYield::Token(token) = item {
                        tokens.push(token.id);
                    }
                    SoloFlow::Continue
                };
                let result = EngineFacts::generate(&engine, &mut pass, &mut emit);
                (result.is_ok(), tokens)
            })
        };
        let (served, tokens) = probe
            .join()
            .expect("the worker thread returns rather than panicking");
        assert!(served, "the generate bridge failed from a bare thread");
        assert_eq!(tokens, vec![65, 66], "the engine's tokens come out through the seam");

        engine.shutdown().await;
    }

    /// The reply loop over the engine's real channel: each `ENC OK` becomes the encoder's `OK` line,
    /// in order. Driven by calling `encode_async` directly — the synchronous `encode_images` wraps it
    /// in a `block_on` that needs a thread not driving the runtime (the blocking-thread test below).
    #[tokio::test]
    async fn the_engine_encoder_collects_the_answers() {
        let (engine, sender) = engine_with(HashMap::new()).await;
        sender
            .send(EngineLine::Other("ENC OK 3 2 2 5".to_string()))
            .await
            .unwrap();
        sender
            .send(EngineLine::Other("ENC OK 7 2 2 9".to_string()))
            .await
            .unwrap();
        let outcome = engine
            .encode_async(
                "ENC /tmp/a.img /tmp/a.part /tmp/b.img /tmp/b.part",
                2,
                "image",
                5.0,
            )
            .await;
        assert_eq!(
            outcome,
            EncodeOutcome::Replied(vec![
                "OK 3 2 2 5".to_string(),
                "OK 7 2 2 9".to_string()
            ])
        );
        let _ = engine.child.lock().await.start_kill();
    }

    #[tokio::test]
    async fn the_engine_encoder_reports_the_refusal() {
        let (engine, sender) = engine_with(HashMap::new()).await;
        sender
            .send(EngineLine::Other("ENC ERR the image is corrupt".to_string()))
            .await
            .unwrap();
        let outcome = engine
            .encode_async("ENC /tmp/a.img /tmp/a.part", 1, "image", 5.0)
            .await;
        assert_eq!(
            outcome,
            EncodeOutcome::Refused(
                "the image could not be read: the image is corrupt".to_string()
            )
        );
        let _ = engine.child.lock().await.start_kill();
    }

    #[tokio::test]
    async fn the_engine_hears_the_engine_end() {
        let (engine, sender) = engine_with(HashMap::new()).await;
        sender.send(EngineLine::Eof).await.unwrap();
        let outcome = engine
            .encode_async("ENC /tmp/a.img /tmp/a.part", 1, "image", 5.0)
            .await;
        assert_eq!(outcome, EncodeOutcome::Died("the engine ended".to_string()));
        let _ = engine.child.lock().await.start_kill();
    }

    #[tokio::test]
    async fn the_gone_engine_is_not_running() {
        let (engine, _sender) = engine_with(HashMap::new()).await;
        {
            let mut child = engine.child.lock().await;
            let _ = child.start_kill();
            let _ = child.wait().await; // reap, so "not running" is deterministic
        }
        let outcome = engine
            .encode_async("ENC /tmp/a.img /tmp/a.part", 1, "image", 5.0)
            .await;
        assert_eq!(
            outcome,
            EncodeOutcome::Died("the engine is not running".to_string())
        );
    }

    /// A silent engine is retired: the wait times out, the child is ended, and the encode reports the
    /// engine did not answer. A short timeout keeps the test quick.
    #[tokio::test]
    async fn the_silent_engine_is_retired() {
        let (engine, _sender) = engine_with(HashMap::new()).await;
        let outcome = engine
            .encode_async("ENC /tmp/a.img /tmp/a.part", 1, "image", 0.3)
            .await;
        assert_eq!(
            outcome,
            EncodeOutcome::Died("the engine did not answer the image command".to_string())
        );
    }

    /// The production path: the synchronous `encode_images` drives its `block_on` from a blocking
    /// thread, which is where the service pipeline will run `Vision` — a `block_on` on a runtime
    /// worker would panic with "cannot start a runtime from within a runtime".
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_engine_encoder_over_a_blocking_thread() {
        let (engine, sender) = engine_with(HashMap::new()).await;
        sender
            .send(EngineLine::Other("ENC OK 3 2 2 5".to_string()))
            .await
            .unwrap();
        let jobs = vec![(PathBuf::from("/tmp/a.img"), PathBuf::from("/tmp/a.part"))];
        let mut encoder = engine.clone();
        let lines = tokio::task::spawn_blocking(move || encoder.encode_images(&jobs, false))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(lines, vec!["OK 3 2 2 5".to_string()]);
        let _ = engine.child.lock().await.start_kill();
    }

    /// The video path end to end: the `ENCV` command, its single `ENC OK` reply, and the pop that turns
    /// the one reply into the answer line. Driven from a blocking thread, as the service pipeline will.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_engine_video_encoder_returns_its_one_answer() {
        let (engine, sender) = engine_with(HashMap::new()).await;
        sender
            .send(EngineLine::Other("ENC OK 3 3 2 12".to_string()))
            .await
            .unwrap();
        let video = PathBuf::from("/tmp/a.mp4");
        let out = PathBuf::from("/tmp/a.part");
        let mut encoder = engine.clone();
        let line = tokio::task::spawn_blocking(move || encoder.encode_video(&video, &out, ""))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(line, "OK 3 3 2 12".to_string());
        let _ = engine.child.lock().await.start_kill();
    }

    #[tokio::test]
    async fn the_engine_reports_its_media_and_video_capabilities() {
        let mut info = HashMap::new();
        info.insert("media_cache".to_string(), "1".to_string());
        info.insert("video".to_string(), "present".to_string());
        let (engine, _sender) = engine_with(info).await;
        assert!(engine.registers_media());
        assert_eq!(engine.video_state().as_deref(), Some("present"));
        // A missing media_cache does not register, and a missing video line is None.
        let (bare, _bare_sender) = engine_with(HashMap::new()).await;
        assert!(!bare.registers_media());
        assert_eq!(bare.video_state(), None);
        let _ = engine.child.lock().await.start_kill();
        let _ = bare.child.lock().await.start_kill();
    }

    /// The production `Engine` serves a completion through the `EngineFacts::generate` seam: a real
    /// child process — a python3 double that speaks the start-up handshake and the GEN reply protocol —
    /// is driven through `generate`, and the tokens it replies with come out as `SoloYield::Token`s.
    /// This is what the scripted doubles (ReplayEngine, RawReplayEngine) never proved: the PRODUCTION
    /// engine over a real process, not a recorded script. It runs on a runtime worker — the shape the
    /// service pipeline uses — where `block_in_place` inside `generate` carries the blocking bridge
    /// while the lifetime reader and the per-request feeder drive the engine on the other workers.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn the_production_engine_serves_tokens_through_the_generate_bridge() {
        let double = engine_double();
        let engine = start(&double, &[], None, None, Arc::new(crate::logbuf::LogBuffer::new()), None)
            .await
            .expect("the engine double starts and reports READY");

        // An ids prompt: the double answers the GEN it reads with two tokens and a DONE.
        let cancel = Arc::new(crate::engine_control::WakeEvent::new());
        let ids = [1u32, 2, 3];
        let mut pass = EnginePass {
            prompt: PassPrompt::Ids(&ids),
            cap: 8,
            sampling: None,
            cancel: &cancel,
            stop_soon: None,
            embeddings: None,
            session: None,
            stamps: None,
            pin_session: false,
        };

        let mut tokens: Vec<i64> = Vec::new();
        let mut emit = |item: SoloYield| -> SoloFlow {
            if let SoloYield::Token(token) = item {
                tokens.push(token.id);
            }
            SoloFlow::Continue
        };

        // The trait method, not the inherent `Engine::generate(payload)` (the async request path's).
        let result = EngineFacts::generate(&engine, &mut pass, &mut emit);
        assert!(result.is_ok(), "the generate bridge failed: {result:?}");
        assert_eq!(tokens, vec![65, 66], "the engine's tokens come out through the seam");

        engine.shutdown().await;
    }

    /// The batched path's DoD: the production `Engine` over a batch-capable python3 double serves
    /// `REQUESTS` concurrent requests through the `EngineFacts::generate` seam. Every request is
    /// admitted to a batch slot; every slot is held while the others are admitted and released when
    /// its request ends; every request's tokens come back to its own request; and the run's window
    /// figures fill from the double's `BT` lines. This is what the replay doubles (all
    /// `batch_slots=0`) never proved: the batched path over a real process, driven concurrently.
    ///
    /// The double reports `batch_slots=REQUESTS` and `continuous=1` — a continuous-batching engine,
    /// so no request ever falls back to a solo `GEN` and every request takes a slot — and it gates
    /// its first batch window until every slot holds a request. The gate is what makes the test
    /// exact: the windows prove all `REQUESTS` ran at once, and since a request resets the run
    /// figures at its start, the gate guarantees every reset preceded the first counted window —
    /// the window totals below are exact, not racy.
    #[tokio::test(flavor = "multi_thread", worker_threads = 8)]
    async fn the_production_engine_batches_concurrent_requests_through_the_generate_bridge() {
        // The concurrent requests and the batch slots: the smallest shape that proves real
        // batching — every request holds a slot while the others are admitted. The runtime gets
        // eight workers: each request's blocking bridge carries one worker (block_in_place), while
        // the lifetime reader, the slot watcher and this test need workers of their own.
        const REQUESTS: usize = 3;
        // The answer cap each request asks for — the BGEN `left` the double serves.
        const CAP: i64 = 8;
        // The engine's stop token: the double ends every reply with it, and the test expects it
        // back as the request's last token.
        const STOP_TOKEN: i64 = 257;
        // Request i's prompt ids are [MARKER + i, MARKER + i + 1]. The double's reply is a
        // deterministic function of the prompt's first id — [REPLY_BASE * m + 1, REPLY_BASE * m +
        // 2, STOP_TOKEN] — so the requests' tokens are tellable apart and provably each its own.
        const MARKER: u32 = 1;
        const REPLY_BASE: i64 = 100;
        // The batch windows each request's slot serves after its admission: the reply is three
        // tokens — one at the admission, the other two as one-token windows.
        const WINDOWS_PER_REQUEST: i64 = 2;
        const WINDOW_TOKENS: i64 = 1;
        // How long the slot watcher waits for every slot to be busy at once, and its polling pace.
        const ALL_BUSY_TIMEOUT: Duration = Duration::from_secs(10);
        const ALL_BUSY_POLL: Duration = Duration::from_millis(5);

        let (double, log_path) = batch_double(REQUESTS, REPLY_BASE, STOP_TOKEN);
        let engine = start(&double, &[], None, None, Arc::new(crate::logbuf::LogBuffer::new()), None)
            .await
            .expect("the batch-capable engine double starts and reports READY");
        assert_eq!(
            engine.batch(),
            REQUESTS,
            "the engine took the batch slots the double reported"
        );

        // The slot watcher observes the held SlotState while the requests run: every slot busy at
        // once is the batch holding them together.
        let slots = Arc::clone(&engine.slots);
        let watcher = tokio::spawn(async move {
            let deadline = tokio::time::Instant::now() + ALL_BUSY_TIMEOUT;
            while tokio::time::Instant::now() < deadline {
                let busy = slots
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .busy
                    .iter()
                    .filter(|&&held| held)
                    .count();
                if busy == REQUESTS {
                    return true;
                }
                tokio::time::sleep(ALL_BUSY_POLL).await;
            }
            false
        });

        // The concurrent requests: each drives the generate seam on its own runtime worker and
        // collects its own tokens.
        let mut handles = Vec::new();
        for i in 0..REQUESTS {
            let engine = engine.clone();
            handles.push(tokio::spawn(async move {
                let cancel = Arc::new(crate::engine_control::WakeEvent::new());
                let ids = [MARKER + i as u32, MARKER + i as u32 + 1];
                let mut pass = EnginePass {
                    prompt: PassPrompt::Ids(&ids),
                    cap: CAP,
                    sampling: None,
                    cancel: &cancel,
                    stop_soon: None,
                    embeddings: None,
                    session: None,
                    stamps: None,
                    pin_session: false,
                };
                let mut tokens: Vec<i64> = Vec::new();
                let mut emit = |item: SoloYield| -> SoloFlow {
                    if let SoloYield::Token(token) = item {
                        tokens.push(token.id);
                    }
                    SoloFlow::Continue
                };
                let result = EngineFacts::generate(&engine, &mut pass, &mut emit);
                (result, tokens)
            }));
        }

        // Every request's tokens come back to its own request — the batch routed them per-request.
        for (i, handle) in handles.into_iter().enumerate() {
            let (result, tokens) = handle.await.expect("the request task does not panic");
            assert!(result.is_ok(), "request {i} failed: {result:?}");
            let base = (MARKER + i as u32) as i64;
            assert_eq!(
                tokens,
                vec![base * REPLY_BASE + 1, base * REPLY_BASE + 2, STOP_TOKEN],
                "request {i}'s tokens come back through its own seam"
            );
        }
        assert!(
            watcher.await.expect("the slot watcher does not panic"),
            "every slot was busy at once: the batch held all {REQUESTS} requests together"
        );

        // The held SlotState reflects the run: every slot released when its request ended, and
        // every one keeps the conversation it served for the next turn. The batched run is shared
        // across the concurrent requests and persists.
        let state = engine.slots.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        assert!(
            state.busy.iter().all(|&busy| !busy),
            "every slot was released when its request ended"
        );
        assert!(
            state.held.iter().all(|&held| held > 0),
            "every slot holds its conversation for the next turn"
        );
        assert!(
            state.used.iter().all(|&used| used > 0.0),
            "every slot recorded when it last ran"
        );
        drop(state);
        assert!(
            engine
                .shared_run
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .is_some(),
            "the batched run is shared across the concurrent requests"
        );

        // The window figures fill from the double's BT lines: every request's slot served
        // WINDOWS_PER_REQUEST one-token windows, and the double's gate guarantees every request
        // started — resetting the figures — before the first window counted, so the totals are
        // exact.
        let windows = REQUESTS as i64 * WINDOWS_PER_REQUEST;
        assert_eq!(
            EngineFacts::window_stats(&engine),
            Some((windows, windows * WINDOW_TOKENS)),
            "the BT windows filled the run figures"
        );

        // The double's log: every request was admitted to a slot, each admission while the slots
        // before it held requests (the holds overlapped), and the first batch window covered every
        // slot at once (the batch ran them together).
        let log = std::fs::read_to_string(&log_path).expect("the batch double wrote its log");
        let admitted: Vec<Vec<&str>> = log
            .lines()
            .filter(|line| line.starts_with("BGEN "))
            .map(|line| line.split(' ').collect())
            .collect();
        assert_eq!(
            admitted.len(),
            REQUESTS,
            "every request was admitted to a batch slot: {log}"
        );
        let holds: Vec<usize> = admitted
            .iter()
            .map(|fields| fields[3].parse().expect("the logged active count"))
            .collect();
        assert_eq!(
            holds,
            (0..REQUESTS).collect::<Vec<_>>(),
            "each request was admitted while the slots before it held requests: {log}"
        );
        let first_window: Option<std::collections::HashSet<usize>> = log
            .lines()
            .find(|line| line.starts_with("WINDOW "))
            .map(|line| {
                line.split(' ')
                    .skip(1)
                    .map(|slot| slot.parse().expect("the logged slot"))
                    .collect()
            });
        assert_eq!(
            first_window,
            Some((0..REQUESTS).collect::<std::collections::HashSet<_>>()),
            "the first batch window covered every slot at once: {log}"
        );

        engine.shutdown().await;
    }

    /// A batch-capable python3 engine double: it reports `batch_slots=REQUESTS` and
    /// `continuous=1` at start-up, holds every `PROMPTI` prompt, and serves each `BGEN` admission
    /// inside a slot — one `T` token plus the admission's `DONE`, then `BADM` (the slot continues),
    /// then the rest of the reply as batch windows: `BT` lines interleaved across every occupied
    /// slot, one token each, ending with the stop token and the slot's `BDONE`. It is the exact
    /// line protocol `generate_batched` sends and expects, mirrored from the `FAKE_BATCH` engine in
    /// `serve/tests/test_parallel.py`.
    ///
    /// The double gates its first window until every slot holds a request, so the windows prove the
    /// batch ran all `REQUESTS` at once. It logs to a per-call file: one
    /// `BGEN <slot> <prompt tokens> <slots active>` line per admission (the active count when the
    /// admission ran — how the test proves the holds overlapped) and one `WINDOW <slots>` line per
    /// batch window. Like `control_double`, the name is unique per call: tests run in parallel, and
    /// a reused name can hit ETXTBSY while a child of a previous run still holds it.
    fn batch_double(requests: usize, reply_base: i64, stop_token: i64) -> (PathBuf, PathBuf) {
        static COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let count = COUNT.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let stem = format!("basalt_batch_double_{}_{count}", std::process::id());
        let path = std::env::temp_dir().join(format!("{stem}.py"));
        let log_path = std::env::temp_dir().join(format!("{stem}.log"));
        // The script's dict literals double their braces: the script is a format! template.
        let script = format!(
            r#"#!/usr/bin/env python3
# A batch-capable engine double for the batched path's DoD test. It reports
# batch_slots=SLOTS and continuous=1 at start-up, holds every PROMPTI prompt, and serves each
# BGEN admission inside a slot: one T token plus the admission's DONE, then BADM (the slot
# continues), then the rest of the reply as batch windows -- BT lines interleaved across every
# occupied slot, one token each, ending with the stop token and the slot's BDONE.
#
# The GATE: the first window waits until every slot holds a request, so the windows prove the
# batch ran all SLOTS requests at once -- and that every request had started (and reset the run
# figures) before any window counted.
#
# It logs one "BGEN <slot> <prompt tokens> <slots active>" line per admission (the active count
# when the admission ran) and one "WINDOW <slots>" line per batch window, to LOG_PATH.
import os
import queue
import sys
import threading
import time

SLOTS = {slots}
STEP = 0.02
GATE_S = 5.0
STOP = {stop}
REPLY_BASE = {reply_base}
LOG_PATH = "{log}"

lines = queue.Queue()
prompts = {{}}
held_slot = {{}}
active = {{}}
gate_until = 0.0
lock = threading.Lock()
log = open(LOG_PATH, "w")


def note(text):
    with lock:
        log.write(text + "\n")
        log.flush()


def emit(*words):
    with lock:
        print(" ".join(str(w) for w in words), flush=True)


def reader():
    hseq = 0
    for raw in sys.stdin:
        line = raw.strip()
        if line.startswith("PROMPTI"):
            parts = line.split()
            ids = [int(x) for x in parts[1].split(",") if x] if len(parts) > 1 else []
            hseq += 1
            with lock:
                prompts[hseq] = ids
            emit("PROMPT", hseq, len(ids))
        elif line:
            lines.put(line)
    lines.put(None)


def reply(ids):
    # A deterministic function of the prompt: marker m answers with
    # [REPLY_BASE * m + 1, REPLY_BASE * m + 2, STOP] -- the test tells the requests apart by it.
    base = ids[0] if ids else 0
    return [REPLY_BASE * base + 1, REPLY_BASE * base + 2, STOP]


def window():
    note("WINDOW " + " ".join(str(b) for b in sorted(active)))
    for b in sorted(active):
        toks, produced, max_new = active[b][0], active[b][1], active[b][2]
        t = toks.pop(0) if toks else STOP
        produced += 1
        emit("BT", b, t)
        if t == STOP or produced >= max_new:
            fin = "stop" if t == STOP else "length"
            emit("BDONE", b, produced, fin, "1.0")
            held_slot[b] = active[b][3] + active[b][4][: produced - 1]
            del active[b]
        else:
            active[b][1] = produced


threading.Thread(target=reader, daemon=True).start()
emit("INFO", "batch_slots=%d" % SLOTS, "continuous=1")
emit("READY", "4096", "stop")

while True:
    try:
        line = lines.get(timeout=STEP if active else None)
    except queue.Empty:
        line = ""
    if line is None or line == "QUIT":
        break
    if not line:
        if active:
            if len(active) < SLOTS and time.monotonic() < gate_until:
                continue
            window()
        continue
    if line.startswith("BGEN "):
        f = line.split()
        slot = int(f[1])
        max_new = int(f[2])
        ids = prompts.get(int(f[-1][1:]), [])
        toks = reply(ids)
        note("BGEN %d %d %d" % (slot, len(ids), len(active)))
        if not active:
            gate_until = time.monotonic() + GATE_S
        emit("T", toks[0])
        emit("DONE", 1, len(ids), "0.0", "1.0", "length", 0, 0, 0)
        active[slot] = [toks[1:], 1, max_new, ids, toks]
        emit("BADM", slot, 1)
    elif line.startswith("PMATCH "):
        h = line.split()[1]
        emit(
            "PMATCH",
            h,
            " ".join("0:%d" % len(held_slot.get(b, [])) for b in range(SLOTS)),
        )
    elif line.startswith("BSTOP "):
        b = int(line.split()[1])
        if b in active:
            active[b][2] = 0
    elif line.startswith("PFREE "):
        with lock:
            prompts.pop(int(line.split()[1]), None)
    elif line.startswith("BYIELD") or line in ("STOP", "STATS"):
        pass
    else:
        emit("ERR", "unknown", line[:20])

sys.stdout.flush()
os._exit(0)
"#,
            slots = requests,
            stop = stop_token,
            reply_base = reply_base,
            log = log_path.display(),
        );
        std::fs::write(&path, script).expect("writes the batch-capable engine double");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))
                .expect("makes the batch double executable");
        }
        (path, log_path)
    }

    /// A python3 engine double written to a temp executable: it reports the start-up handshake (an INFO
    /// fact, then READY with a context and the stop token), reads the one request line the service
    /// writes, then streams two tokens and a DONE — the exact line shapes `SoloRun::feed` parses. It is
    /// python3 rather than a shell script because `sh`'s `printf` block-buffers into a pipe, while
    /// python3 with `flush=True` pushes every line to the reader as it is written.
    fn engine_double() -> std::path::PathBuf {
        let path = std::env::temp_dir().join("basalt_generate_bridge_double.py");
        std::fs::write(
            &path,
            "#!/usr/bin/env python3\n\
             import sys\n\
             print(\"INFO batch_slots=0\", flush=True)\n\
             print(\"READY 4096 stop\", flush=True)\n\
             sys.stdin.readline()\n\
             print(\"T 65\", flush=True)\n\
             print(\"T 66\", flush=True)\n\
             print(\"DONE 2 140 1.0 1.0 length 0 0 99\", flush=True)\n",
        )
        .expect("writes the engine double");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))
                .expect("makes the engine double executable");
        }
        path
    }

    /// A python3 engine double that speaks the start-up handshake and then answers the control
    /// commands the production engine's control seams send: TRIM/VRAM reply with their figures,
    /// SLEEP/WAKE with the VRAM family's reply shape, TRACE with a dump path, CACHE CLEAR with the
    /// emptied-cache figures, and it loops so several commands can be driven in one test. It
    /// initialises CUDA best-effort at start-up: a child that called `cuInit` is checkpointable, so
    /// the sleep/wake seam can drive the real driver over it (a machine without libcuda keeps the
    /// double alive and its sleep degrades, exactly as Python's does). As with `engine_double`,
    /// python3 with `flush=True` pushes every line to the reader as it is written.
    fn control_double() -> std::path::PathBuf {
        // A unique file per call: tests run in parallel, and rewriting a script another test is
        // exec'ing fails with ETXTBSY ("Text file busy", os error 26); the process id keeps the
        // name unique across runs too, so a child of a previous run still holding the old file
        // cannot make this run's exec of the reused name fail the same way.
        static COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let count = COUNT.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let path = std::env::temp_dir()
            .join(format!("basalt_control_double_{}_{count}.py", std::process::id()));
        std::fs::write(
            &path,
            r#"#!/usr/bin/env python3
import ctypes
import sys
# Best-effort CUDA init: the sleep/wake seam checkpoints this process with the real driver, and a
# child that never called cuInit reads CUDA_ERROR_NOT_INITIALIZED. A machine without libcuda keeps
# the double alive; its sleep degrades, exactly as Python's does.
try:
    _cuda = ctypes.CDLL("libcuda.so.1")
    _cuda.cuInit(0)
except (OSError, AttributeError):
    pass
print("INFO batch_slots=0", flush=True)
print("READY 4096 stop", flush=True)
while True:
    line = sys.stdin.readline()
    if not line:
        break
    line = line.strip()
    if line.startswith("TRIM"):
        print("TRIM before_mib=1024 after_mib=2048", flush=True)
    elif line.startswith("VRAM"):
        print("VRAM expert_slots=8 vram_free_mib=512", flush=True)
    elif line in ("SLEEP", "WAKE"):
        # Python's `_vram_command("SLEEP"/"WAKE")` reads the VRAM family's reply shape.
        print("VRAM expert_slots=8 vram_free_mib=512", flush=True)
    elif line == "TRACE":
        print("TRACE path=/tmp/basalt-trace.bin", flush=True)
    elif line == "CACHE CLEAR":
        print("CACHE conversations=3 ram_mib=64 disk_conversations=0 disk_mib=0", flush=True)
    elif line == "QUIT":
        break
"#,
        )
        .expect("writes the control double");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))
                .expect("makes the control double executable");
        }
        path
    }

    /// A python3 engine double that ignores every command — QUIT included — and survives its
    /// stdin's EOF: only SIGTERM ends it. The terminate rung's real-process counterpart (Python's
    /// `test_close_terminates_before_it_kills`: an engine that ignores QUIT is terminated first;
    /// kill is the last resort).
    fn stubborn_double() -> std::path::PathBuf {
        // A unique file per call: tests run in parallel, and rewriting a script another test is
        // exec'ing fails with ETXTBSY ("Text file busy", os error 26); the process id keeps the
        // name unique across runs too, so a child of a previous run still holding the old file
        // cannot make this run's exec of the reused name fail the same way.
        static COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let count = COUNT.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let path = std::env::temp_dir()
            .join(format!("basalt_stubborn_double_{}_{count}.py", std::process::id()));
        std::fs::write(
            &path,
            r#"#!/usr/bin/env python3
import sys
import time
print("INFO batch_slots=0", flush=True)
print("READY 4096 stop", flush=True)
while True:
    line = sys.stdin.readline()
    if not line:
        # QUIT's stdin close reads EOF here: keep running — only SIGTERM ends this double.
        time.sleep(0.05)
        continue
    # Every command is ignored, QUIT included: this double is the terminate rung's subject.
"#,
        )
        .expect("writes the stubborn double");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))
                .expect("makes the stubborn double executable");
        }
        path
    }

    /// The production `Engine` answers its control commands over a real process: the TRIM/VRAM/TRACE/
    /// CACHE CLEAR seams send their command over the engine's stdin and read the engine's reply back,
    /// parsed into the figures Python's `_vram_command`/`trace`/`clear_cache` return. This is the
    /// control half of the EngineControl port over the PRODUCTION engine (the `ControlEngine` double
    /// only proved the service layer's contract), driven on a runtime worker where each seam's
    /// `block_in_place` carries its blocking exchange. The liveness facts (`alive`/`pid`/`held_mib`)
    /// read the child and its `/proc` status the same way.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn the_production_engine_answers_control_commands_over_its_command_channel() {
        let double = control_double();
        let engine = start(&double, &[], None, None, Arc::new(crate::logbuf::LogBuffer::new()), None)
            .await
            .expect("the engine double starts and reports READY");

        // The liveness facts: the engine is alive while its process runs, reports its PID, and the
        // RAM its process holds reads from its /proc status.
        assert_eq!(EngineFacts::alive(&engine), Some(true), "the running engine is alive");
        assert!(EngineFacts::pid(&engine).is_some(), "the engine reports its PID");
        assert!(
            EngineFacts::held_mib(&engine).is_some(),
            "the engine's held RAM reads from /proc"
        );

        // Each control command goes out over stdin and its reply comes back parsed.
        assert!(EngineFacts::supports_trim(&engine));
        assert!(EngineFacts::supports_trace(&engine));
        assert!(EngineFacts::supports_clear_cache(&engine));
        assert!(EngineFacts::supports_vram(&engine));

        let trim = EngineFacts::trim(&engine).expect("TRIM is answered");
        assert_eq!(trim.get("before_mib"), Some(&Value::from(1024i64)));
        assert_eq!(trim.get("after_mib"), Some(&Value::from(2048i64)));

        let vram = EngineFacts::vram(&engine, Some(512)).expect("VRAM is answered");
        assert_eq!(vram.get("expert_slots"), Some(&Value::from(8i64)));
        assert_eq!(vram.get("vram_free_mib"), Some(&Value::from(512i64)));

        let trace = EngineFacts::trace(&engine).expect("TRACE is answered");
        assert_eq!(
            trace.get("path"),
            Some(&Value::String("/tmp/basalt-trace.bin".to_string()))
        );

        let cache = EngineFacts::clear_cache(&engine).expect("CACHE CLEAR is answered");
        assert_eq!(cache.get("conversations"), Some(&Value::from(3i64)));
        assert_eq!(cache.get("ram_mib"), Some(&Value::from(64i64)));

        engine.shutdown().await;
    }

    /// The production `Engine` sleeps and wakes over a real process: SLEEP sends its command and the
    /// driver checkpoints the child (its GPU state to host memory, the VRAM released), WAKE restores
    /// the state and the command refills the caches — with the refusal paths Python's `sleep`/`wake`
    /// define: a refused RAM check wakes the engine back, a blocked wake leaves it asleep, and a wake
    /// whose state cannot come back ends the engine with its death note. This drives the real
    /// `suspend` driver over the real child — the double initialised CUDA, so the driver can move its
    /// state — on a runtime worker where each seam's `block_in_place` carries its blocking exchange.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn the_production_engine_sleeps_and_wakes_over_its_command_channel() {
        let double = control_double();
        let engine = start(&double, &[], None, None, Arc::new(crate::logbuf::LogBuffer::new()), None)
            .await
            .expect("the engine double starts and reports READY");

        // The refusal path, on any machine: a RAM check that refuses leaves the engine as it was —
        // the SLEEP went out, the WAKE-back came back, and the engine still answers.
        let no_room = || -> Result<(), ControlFailure> {
            Err(ControlFailure::Refused("the GPU state would not fit in RAM".to_string()))
        };
        let error = EngineFacts::sleep(&engine, &no_room)
            .expect_err("the refused sleep wakes the engine back and returns the refusal");
        assert!(matches!(error, ControlFailure::Refused(_)), "{error:?}");
        assert!(!EngineFacts::asleep(&engine), "a refused sleep leaves the engine awake");
        assert!(
            EngineFacts::trim(&engine).is_ok(),
            "the engine answers after the refused sleep"
        );

        if suspend::available() {
            // The full cycle where the driver exists: the double initialised CUDA, so the driver
            // moves its GPU state out on sleep and back on wake.
            EngineFacts::sleep(&engine, &|| Ok(()))
                .expect("the driver suspends the double");
            assert!(EngineFacts::asleep(&engine), "the engine is asleep");
            assert_eq!(
                EngineFacts::alive(&engine),
                Some(true),
                "a sleeping engine still runs: its state is in host memory"
            );

            // The blocked wake: the VRAM its state needs is not free, and the engine is untouched.
            let blocked = EngineFacts::wake(&engine, &|_parked| {
                Some("pid 999 holds the VRAM".to_string())
            })
            .expect_err("the wake is blocked");
            assert!(matches!(blocked, ServerFailure::WakeBlocked(_)), "{blocked:?}");
            assert!(
                EngineFacts::asleep(&engine),
                "a blocked wake leaves the engine asleep"
            );

            // The wake that comes back: the driver's time is recorded, the caches refill, and the
            // engine answers after — the command channel survived the checkpoint.
            EngineFacts::wake(&engine, &|_parked| None).expect("the driver restores the state");
            assert!(!EngineFacts::asleep(&engine), "the engine is awake");
            assert!(EngineFacts::restore_s(&engine) > 0.0, "the restore time is recorded");
            assert!(
                EngineFacts::trim(&engine).is_ok(),
                "the engine answers after the wake"
            );
        } else {
            // A machine without the driver degrades exactly as Python's does: the SLEEP exchange ran,
            // the driver refused, and the engine woke itself back — asleep was never set.
            let error = EngineFacts::sleep(&engine, &|| Ok(()))
                .expect_err("the driver cannot suspend here");
            assert!(matches!(error, ControlFailure::Refused(_)), "{error:?}");
            assert!(!EngineFacts::asleep(&engine), "a failed suspend leaves the engine awake");
            assert!(
                EngineFacts::trim(&engine).is_ok(),
                "the engine answers after the failed sleep"
            );
        }

        // The failed wake, on any machine: an engine that never slept has no GPU state to restore —
        // the driver refuses, the engine is ended, and its death note is the failed wake (Python's
        // `wake` failure path), exactly as a state that cannot come back ends it.
        let other = start(&double, &[], None, None, Arc::new(crate::logbuf::LogBuffer::new()), None)
            .await
            .expect("a second engine double starts");
        let died = EngineFacts::wake(&other, &|_parked| None)
            .expect_err("a wake with no GPU state to restore fails");
        assert!(matches!(died, ServerFailure::EngineDied(_)), "{died:?}");
        let note = EngineFacts::death_note(&other);
        assert!(
            note.starts_with("waking the model failed"),
            "the death note is the failed wake: {note}"
        );
        assert_eq!(
            EngineFacts::alive(&other),
            Some(false),
            "the failed wake ended the engine"
        );
        assert!(!EngineFacts::asleep(&other), "the failed wake leaves the engine not asleep");
        assert!(
            EngineFacts::restore_s(&other) > 0.0,
            "the failed wake still records the driver's time"
        );

        engine.shutdown().await;
    }

    /// The production `Engine` unloads over a real process: `unload` sends QUIT, the child ends and
    /// `unloaded` reads back true — Python's `unload` is the close plus the flag. The escalation is
    /// real too: a double that ignores QUIT and survives its stdin's EOF is terminated (SIGTERM),
    /// and the unload still succeeds — Python's `test_close_terminates_before_it_kills` over a real
    /// child. `reap` collects a child that died behind the engine's back, and a parked engine's
    /// `discard` kills it where it sleeps — no QUIT, no state back — then unloads it. `EngineStuck`
    /// needs a child that survives SIGKILL (Python's D-state); no test double produces one, and
    /// Python's own lifecycle tests mock that far too.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn the_production_engine_unloads_over_its_command_channel() {
        let double = control_double();
        let engine = start(&double, &[], None, None, Arc::new(crate::logbuf::LogBuffer::new()), None)
            .await
            .expect("the engine double starts and reports READY");

        assert!(
            EngineFacts::supports_unload(&engine),
            "the production engine answers the unload seam"
        );
        assert!(!EngineFacts::unloaded(&engine), "a loaded engine is not unloaded");

        // The unload: QUIT down the pipe, the child ends, the flag is set.
        EngineFacts::unload(&engine).expect("the engine unloads");
        assert!(EngineFacts::unloaded(&engine), "the unload sets the unloaded flag");
        assert_eq!(
            EngineFacts::alive(&engine),
            Some(false),
            "the child ended with the QUIT"
        );
        assert!(!engine.alive().await, "the engine's own alive check agrees");

        // Python: `proc is None` — a second close is the no-op it is, and the flag stands.
        EngineFacts::close(&engine).expect("the closed engine's close is a no-op");
        assert!(EngineFacts::unloaded(&engine), "the no-op close keeps the flag");

        // The terminate rung: a double that ignores QUIT is terminated, not killed — SIGTERM is
        // enough, and the unload succeeds (Python's escalation, over a real child).
        let stubborn = stubborn_double();
        let other = start(&stubborn, &[], None, None, Arc::new(crate::logbuf::LogBuffer::new()), None)
            .await
            .expect("the stubborn double starts");
        EngineFacts::unload(&other).expect("the stubborn engine unloads via the terminate rung");
        assert!(
            EngineFacts::unloaded(&other),
            "the terminated engine reads back unloaded"
        );

        // The reap: a child that died behind the engine's back — the engine has not closed and the
        // child is gone. The reap collects it; the unload flag stays false (Python: reap is not an
        // unload), and the engine now reads as closed — a further close is the no-op.
        let reaped_double = control_double();
        let reaped = start(&reaped_double, &[], None, None, Arc::new(crate::logbuf::LogBuffer::new()), None)
            .await
            .expect("the reaped double starts");
        let _ = reaped.child.lock().await.start_kill();
        let _ = tokio::time::timeout(QUIT_TIMEOUT, reaped.child.lock().await.wait()).await;
        EngineFacts::reap(&reaped).expect("the ended engine's child is reaped");
        assert!(!EngineFacts::unloaded(&reaped), "the reap is not an unload");
        EngineFacts::close(&reaped).expect("the reaped engine's close is a no-op");

        // The discard of a parked engine: it is killed where it sleeps — no QUIT (its CUDA state is
        // gone), no state back — and then unloaded, as Python's `discard` does.
        if suspend::available() {
            let parked_double = control_double();
            let parked = start(&parked_double, &[], None, None, Arc::new(crate::logbuf::LogBuffer::new()), None)
                .await
                .expect("the parked double starts");
            EngineFacts::sleep(&parked, &|| Ok(()))
                .expect("the driver suspends the double");
            assert!(EngineFacts::asleep(&parked), "the engine is parked");
            EngineFacts::discard(&parked).expect("the parked engine discards");
            assert!(
                EngineFacts::unloaded(&parked),
                "the discarded engine reads back unloaded"
            );
            assert_eq!(
                EngineFacts::alive(&parked),
                Some(false),
                "the sleeping child was killed where it slept"
            );
            assert!(
                !EngineFacts::asleep(&parked),
                "the discard gives no state back: the engine is not asleep"
            );
        }
    }

    /// A real python3 engine double that reports its prompt-read progress on the wire, as the real
    /// engine does: `PP`/`PL` lines mid-prompt (feeding the engine-level `progress`/
    /// `prefill_tok_s_mean` and the thread-local `tl.state`), then the token stream and the `DONE`
    /// line carrying the reply's figures (the rebind Python's `_parse_done` makes). Unique file per
    /// call for the same reason [`control_double`]'s is.
    fn progress_double() -> std::path::PathBuf {
        static COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let count = COUNT.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let path = std::env::temp_dir()
            .join(format!("basalt_progress_double_{}_{count}.py", std::process::id()));
        std::fs::write(
            &path,
            r#"#!/usr/bin/env python3
import sys
print("INFO batch_slots=0", flush=True)
print("READY 4096 stop", flush=True)
sys.stdin.readline()
print("PP 40 140 12.5", flush=True)
print("PL 140 140 25.0 5600.0", flush=True)
print("T 65", flush=True)
print("T 66", flush=True)
print("DONE 2 140 25.0 25.0 length 0 0 0", flush=True)
while sys.stdin.readline():
    pass
"#,
        )
        .expect("write the progress double");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))
                .expect("makes the progress double executable");
        }
        path
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn the_production_engine_reports_its_run_figures_from_real_replies() {
        let double = progress_double();
        let engine = start(&double, &[], None, None, Arc::new(crate::logbuf::LogBuffer::new()), None)
            .await
            .expect("the progress double starts and reports READY");

        // Nothing stated yet: `last`/`progress`/`prefill_tok_s_mean` are `None` (Python's `{}` and
        // `None` before the first run), and the reported prompt state is the empty one.
        assert!(EngineFacts::last(&engine).is_none());
        assert_eq!(EngineFacts::gen(&engine), Some(1));
        assert!(EngineFacts::progress(&engine).is_none());
        assert!(EngineFacts::prefill_tok_s_mean(&engine).is_none());
        assert_eq!(
            EngineFacts::prompt_progress(&engine).unwrap_or_default(),
            ProgressState::default()
        );

        // Serve one completion; the run's PP/PL/DONE lines persist the figures.
        let cancel = Arc::new(crate::engine_control::WakeEvent::new());
        let ids = [1u32, 2, 3];
        let mut pass = EnginePass {
            prompt: PassPrompt::Ids(&ids),
            cap: 8,
            sampling: None,
            cancel: &cancel,
            stop_soon: None,
            embeddings: None,
            session: None,
            stamps: None,
            pin_session: false,
        };
        let mut tokens: Vec<i64> = Vec::new();
        let mut emit = |item: SoloYield| -> SoloFlow {
            if let SoloYield::Token(token) = item {
                tokens.push(token.id);
            }
            SoloFlow::Continue
        };
        let result = EngineFacts::generate(&engine, &mut pass, &mut emit);
        assert!(
            result.is_ok(),
            "the generate bridge failed: {result:?}"
        );
        assert_eq!(tokens, vec![65, 66]);

        // The DONE line's figures are persisted as the engine's `last`, stamped with the durable
        // rebind generation the service's staleness check compares (`before_gen`).
        let last = EngineFacts::last(&engine).expect("the run's figures persisted");
        assert_eq!(last.last_gen, 1, "the rebind generation is durable");
        assert_eq!(last.last.generated, Some(2), "the reply's generated count");
        assert_eq!(
            last.last.prompt_tokens, Some(140),
            "the reply's prompt count"
        );
        assert_eq!(last.last.finish.as_deref(), Some("length"));
        assert_eq!(
            last.read_ms, 25.0,
            "the DONE's prompt-read ms, as Python folds it"
        );
        // The PP/PL lines filled the engine-level progress reads, as Python's `_note_read`/
        // `_note_live` do: the last PL line put the prompt at 140 of 140 and stated the prefill.
        assert_eq!(EngineFacts::progress(&engine), Some((140, 140)));
        assert_eq!(EngineFacts::prefill_tok_s_mean(&engine), Some(5600.0));
        // The thread-local `tl.state` the engine reports: the run's read, as Python's does.
        let state = EngineFacts::prompt_progress(&engine).expect("the engine reports its state");
        assert_eq!((state.read, state.total), (Some(140), Some(140)));
        assert_eq!(state.ms, Some(25.0));
        engine.shutdown().await;
    }

    /// A real python3 engine double that states its slot's console figures mid-run — an `XSLOT`
    /// line — exactly as the real engine does during a batch request; the reader routes it to the
    /// engine's console (Python's reader feeds it from `process_run.py:107-108`). Unique file per
    /// call for the same reason [`control_double`]'s is.
    fn console_double() -> std::path::PathBuf {
        static COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let count = COUNT.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let path = std::env::temp_dir()
            .join(format!("basalt_console_double_{}_{count}.py", std::process::id()));
        std::fs::write(
            &path,
            r#"#!/usr/bin/env python3
import sys
print("INFO batch_slots=0", flush=True)
print("READY 4096 stop", flush=True)
sys.stdin.readline()
print("XSLOT 0 3 120 40 50 10 2 2/1,1/1", flush=True)
print("T 65", flush=True)
print("T 66", flush=True)
print("DONE 2 140 1.0 1.0 length 0 0 0", flush=True)
while sys.stdin.readline():
    pass
"#,
        )
        .expect("write the console double");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))
                .expect("makes the console double executable");
        }
        path
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn the_production_engine_feeds_its_console_from_real_slot_lines() {
        let double = console_double();
        let engine = start(&double, &[], None, None, Arc::new(crate::logbuf::LogBuffer::new()), None)
            .await
            .expect("the console double starts and reports READY");

        let console = EngineFacts::console(&engine).expect("the engine carries a console");
        let before = console.slot(0, None, monotonic_secs());
        assert!(
            before["hit"].is_null(),
            "slot 0 has no figures before any console line: {before}"
        );

        // Serve one completion; the run's XSLOT line reaches the engine's console.
        let cancel = Arc::new(crate::engine_control::WakeEvent::new());
        let ids = [1u32, 2, 3];
        let mut pass = EnginePass {
            prompt: PassPrompt::Ids(&ids),
            cap: 8,
            sampling: None,
            cancel: &cancel,
            stop_soon: None,
            embeddings: None,
            session: None,
            stamps: None,
            pin_session: false,
        };
        let mut tokens: Vec<i64> = Vec::new();
        let mut emit = |item: SoloYield| -> SoloFlow {
            if let SoloYield::Token(token) = item {
                tokens.push(token.id);
            }
            SoloFlow::Continue
        };
        let result = EngineFacts::generate(&engine, &mut pass, &mut emit);
        assert!(result.is_ok(), "the generate bridge failed: {result:?}");
        assert_eq!(tokens, vec![65, 66]);

        // The /slots row the console now answers with: the run's figures — the drafts the slot's
        // run accepted and offered, and the per-position accept rates they sum to.
        let row = console.slot(0, None, monotonic_secs());
        assert_eq!(
            row["drafts_accepted"],
            serde_json::json!(3),
            "the drafts the run's slot accepted: {row}"
        );
        assert_eq!(
            row["drafts_offered"],
            serde_json::json!(2),
            "the drafts the run's slot offered: {row}"
        );
        assert_eq!(
            row["accept_pos"],
            serde_json::json!([2.0, 1.0]),
            "the per-position accept rates: {row}"
        );
        engine.shutdown().await;
    }

    /// A python3 engine double that counts its launches in a marker file and misbehaves on a chosen
    /// launch: launch `fail_on` exits before READY (a start that exits before READY — what Python's
    /// `restart` retries), launch `refuse_on` exits `SETTINGS_REFUSED_EXIT` before READY (a settings
    /// refusal — what Python's `restart` raises as it is, without retrying). `0` means "never".
    /// Every other launch is a clean start-up. Returns the script and its marker file.
    fn counting_double(fail_on: i64, refuse_on: i64) -> (std::path::PathBuf, std::path::PathBuf) {
        // A unique file per call: tests run in parallel, and rewriting a script another test is
        // exec'ing fails with ETXTBSY ("Text file busy", os error 26).
        static COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let count = COUNT.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let stem = format!("basalt_counting_double_{}_{count}", std::process::id());
        let path = std::env::temp_dir().join(format!("{stem}.py"));
        let marker = std::env::temp_dir().join(format!("{stem}.count"));
        std::fs::write(
            &path,
            format!(
                r#"#!/usr/bin/env python3
import os
import sys
marker = "{marker}"
count = 0
if os.path.exists(marker):
    count = int(open(marker).read())
count += 1
open(marker, "w").write(str(count))
if count == {fail_on}:
    sys.exit(1)
if count == {refuse_on}:
    sys.exit(78)
print("INFO batch_slots=0", flush=True)
print("READY 4096 stop", flush=True)
while True:
    line = sys.stdin.readline()
    if not line or line.strip() == "QUIT":
        break
"#,
                marker = marker.display(),
                fail_on = fail_on,
                refuse_on = refuse_on,
            ),
        )
        .expect("writes the counting double");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))
                .expect("makes the counting double executable");
        }
        (path, marker)
    }

    /// The production `Engine`'s lifecycle seams over a real child: `restart` closes the engine and
    /// starts it again — the new generation answers its command channel — and a start that exits
    /// before READY is retried (the retry wait shortened here), while a settings refusal
    /// (`SETTINGS_REFUSED_EXIT`) is raised as it is, unretried. `apply_vram_reserve` re-applies the
    /// VRAM reserve over the command channel; `log_path` reads back the engine's log (None when it
    /// runs without one); `exit_code` reads None while the engine runs and the ended child's status
    /// after — negative for a signal death, as Python's `returncode` is; `load_status` degrades to
    /// the empty map Python's log=None engine carries (its narrator lands with the log port).
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn the_production_engine_lifecycle_seams_work_over_a_real_child() {
        let logs = Arc::new(crate::logbuf::LogBuffer::new());
        let double = control_double();
        let engine = start(&double, &[], None, None, Arc::clone(&logs), None)
            .await
            .expect("the engine double starts and reports READY");

        // The first generation: its facts come from the real start-up handshake.
        assert_eq!(
            EngineFacts::gen(&engine),
            Some(1),
            "the first activation is generation 1"
        );
        assert_eq!(
            EngineFacts::max_context(&engine),
            4096,
            "READY states the context"
        );
        assert_eq!(
            EngineFacts::alive(&engine),
            Some(true),
            "the engine runs"
        );

        // log_path: an engine started without a log reports None (Python's `self.log_path`).
        assert_eq!(
            EngineFacts::log_path(&engine),
            None,
            "an engine without a log reports None"
        );
        // load_status degrades exactly as Python's log=None engine's does: the empty map — the
        // narrator that fills it lands with the log port.
        assert_eq!(
            EngineFacts::load_status(&engine),
            Some(Map::new()),
            "the engine without a log narrator carries the empty load status"
        );
        // exit_code while the engine runs: Python's `proc.wait(timeout=5)` times out → None.
        assert_eq!(
            EngineFacts::exit_code(&engine),
            None,
            "a running engine has no exit code"
        );

        // restart: the engine is closed and started again — the new generation answers.
        EngineFacts::restart(&engine, Some(2)).expect("the restart starts the engine again");
        assert_eq!(
            EngineFacts::gen(&engine),
            Some(2),
            "the restart activates a new generation"
        );
        assert_eq!(
            EngineFacts::max_context(&engine),
            4096,
            "the new start-up states the context"
        );
        assert_eq!(
            EngineFacts::alive(&engine),
            Some(true),
            "the restarted engine runs"
        );
        // apply_vram_reserve: the VRAM reserve is re-applied over the new generation's command
        // channel (the control double answers VRAM with its figures).
        EngineFacts::apply_vram_reserve(&engine, 512)
            .expect("the VRAM reserve is re-applied over the restarted engine");

        // The retry path: a double whose second launch exits before READY. Python's restart retries
        // such a start RESTART_RETRY_S apart; the wait is shortened here.
        let (flaky, flaky_marker) = counting_double(2, 0);
        let flaky_engine = start(&flaky, &[], None, None, Arc::clone(&logs), None)
            .await
            .expect("the flaky double starts on its first launch");
        flaky_engine
            .restart_retry_s
            .store(0.05f64.to_bits(), Ordering::SeqCst);
        EngineFacts::restart(&flaky_engine, Some(3))
            .expect("the retry starts the engine after the failed launch");
        assert_eq!(
            EngineFacts::gen(&flaky_engine),
            Some(2),
            "the retried start activates"
        );
        let launches: i64 = std::fs::read_to_string(&flaky_marker)
            .expect("reads the launch count")
            .trim()
            .parse()
            .expect("the launch count is a number");
        assert_eq!(
            launches, 3,
            "three launches: the first start, the failed restart try, the retry"
        );

        // The settings refusal: a double whose second launch exits SETTINGS_REFUSED_EXIT. Python's
        // restart does not retry a refusal — it raises as it is.
        let (refusing, refusing_marker) = counting_double(0, 2);
        let refusing_engine = start(&refusing, &[], None, None, Arc::clone(&logs), None)
            .await
            .expect("the refusing double starts on its first launch");
        refusing_engine
            .restart_retry_s
            .store(0.05f64.to_bits(), Ordering::SeqCst);
        let refused = EngineFacts::restart(&refusing_engine, Some(3))
            .expect_err("the settings refusal is raised, not retried");
        assert!(
            matches!(refused, ServerFailure::EngineStartError { .. }),
            "the refusal is an EngineStartError: {refused:?}"
        );
        let launches: i64 = std::fs::read_to_string(&refusing_marker)
            .expect("reads the launch count")
            .trim()
            .parse()
            .expect("the launch count is a number");
        assert_eq!(
            launches, 2,
            "two launches only: the first start and the refused restart try — no retry followed"
        );

        // log_path reads back the engine's log: an engine started with one reports it.
        let log_path =
            std::env::temp_dir().join(format!("basalt_lifecycle_log_{}.log", std::process::id()));
        let logged = start(&double, &[], None, Some(&log_path), Arc::clone(&logs), None)
            .await
            .expect("the logged engine double starts");
        assert_eq!(
            EngineFacts::log_path(&logged),
            Some(log_path.display().to_string()),
            "the engine reports the log it was started with"
        );
        logged.shutdown().await;

        // exit_code of an ended engine: the QUIT ended it with 0.
        engine.shutdown().await;
        assert_eq!(
            EngineFacts::exit_code(&engine),
            Some(0),
            "the QUIT ended the engine with 0"
        );
        // A signal death reads as Python's negative returncode.
        let signaled = start(&double, &[], None, None, Arc::clone(&logs), None)
            .await
            .expect("a third engine double starts");
        signaled.signal_child(libc::SIGKILL).await;
        assert!(
            signaled.wait_exited(Duration::from_secs(5)).await,
            "the killed child is reaped"
        );
        assert_eq!(
            EngineFacts::exit_code(&signaled),
            Some(-9),
            "a signal death reads as the negative signal, as Python's returncode is"
        );
    }

    /// The production `Engine`'s slot-observability seams over a real child: `queue_depth` reads
    /// the held `SlotState`'s real count — the waiters and admission places Python's
    /// `EngineSlots.queue_depth` (`process_slots.py:366-369`) counts — and a solo engine's line
    /// reads `Some(0)`, the real figure (its admission is only filled by the batched path's
    /// `_take_control`/`admission.join`, a later slice). `window_stats` reads the engine's window
    /// figures — `(0, 0)` on a solo engine, the `getattr` default Python's own solo engine returns
    /// (`process.py:205`); the batched path's `BT`-line counting (`_count_window`,
    /// `process_batch.py:461`) fills them when that port lands. A restart rebuilds the per-slot
    /// arrays for the new generation (Python's `_activate`, `process.py:476-491`) from the batch
    /// the new start-up reported, and leaves the server's waiters (`process.py:298`).
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn the_production_engine_answers_its_queue_depth_and_window_figures() {
        let logs = Arc::new(crate::logbuf::LogBuffer::new());
        let double = control_double();
        let engine = start(&double, &[], None, None, Arc::clone(&logs), None)
            .await
            .expect("the engine double starts and reports READY");

        // A solo engine (the double reports `batch_slots=0`): its admission line is empty and its
        // windows uncounted — the real figures, and the ones Python's solo engine states.
        assert_eq!(
            EngineFacts::queue_depth(&engine),
            Some(0),
            "a solo engine's line is empty"
        );
        assert_eq!(
            EngineFacts::window_stats(&engine),
            Some((0, 0)),
            "a solo engine counts no windows"
        );

        // The seam reads the held `SlotState`'s real count: a waiter and an admission place move
        // it, exactly as Python's `waiting + len(self.admission)` does
        // (`process_slots.py:366-369`).
        {
            let mut slots = engine.slots.lock().unwrap();
            slots.waiting += 1;
            slots.admission.join(None);
        }
        assert_eq!(
            EngineFacts::queue_depth(&engine),
            Some(2),
            "the seam reports the held SlotState's real count"
        );

        // The window figures are the run's: the batched path's `BT`-line counting fills them, and
        // the seam reports what the engine holds.
        {
            let mut figs = engine.run_figs.lock().unwrap();
            figs.windows = 2;
            figs.tokens = 5;
        }
        assert_eq!(
            EngineFacts::window_stats(&engine),
            Some((2, 5)),
            "the seam reports the engine's window figures"
        );

        // A restart rebuilds the per-slot arrays for the new generation from the batch the new
        // start-up reported (Python's `_activate`, `process.py:476-491`), and leaves the server's
        // waiters (`process.py:298`): the depth survives, the generation moves with the engine's.
        EngineFacts::restart(&engine, Some(2)).expect("the restart starts the engine again");
        assert_eq!(
            EngineFacts::gen(&engine),
            Some(2),
            "the restart activates a new generation"
        );
        {
            let slots = engine.slots.lock().unwrap();
            assert_eq!(
                slots.gen, 2,
                "the slot bookkeeping moves to the new generation"
            );
            assert_eq!(
                slots.batch, 0,
                "the arrays are sized by the new start-up's reported batch"
            );
            assert!(
                slots.busy.is_empty() && slots.order.is_empty(),
                "a zero-slot engine's arrays are empty"
            );
        }
        assert_eq!(
            EngineFacts::queue_depth(&engine),
            Some(2),
            "the server's waiters survive the restart"
        );

        engine.shutdown().await;
    }

    // -- GENT construction --------------------------------------------------

    #[test]
    fn py_float_repr_matches_python_for_ordinary_values() {
        assert_eq!(py_float_repr(0.7), "0.7");
        assert_eq!(py_float_repr(1.0), "1.0"); // Python's repr keeps the .0
        assert_eq!(py_float_repr(0.0), "0.0");
        assert_eq!(py_float_repr(2.5), "2.5");
        assert_eq!(py_float_repr(-0.25), "-0.25");
        assert_eq!(py_float_repr(0.30000000000000004), "0.30000000000000004");
    }

    #[test]
    fn sampling_keys_omits_absent_and_noop_fields() {
        // An empty sampling sends nothing.
        assert_eq!(sampling_keys(&Sampling::default()).unwrap(), "");
        // A repetition penalty of 1 and zero penalties change nothing, so they are not sent.
        let noop = Sampling {
            repetition_penalty: Some(1.0),
            frequency_penalty: Some(0.0),
            presence_penalty: Some(0.0),
            ..Default::default()
        };
        assert_eq!(sampling_keys(&noop).unwrap(), "");
    }

    #[test]
    fn sampling_keys_formats_the_common_fields_in_order() {
        let sampling = Sampling {
            temperature: Some(0.7),
            top_p: Some(0.95),
            top_k: Some(40),
            seed: Some(1234),
            ..Default::default()
        };
        assert_eq!(
            sampling_keys(&sampling).unwrap(),
            " temperature=0.7 top_p=0.95 top_k=40 seed=1234"
        );
    }

    #[test]
    fn sampling_keys_sends_penalties_with_the_default_window() {
        let sampling = Sampling {
            frequency_penalty: Some(0.5),
            ..Default::default()
        };
        assert_eq!(
            sampling_keys(&sampling).unwrap(),
            " penalty_freq=0.5 penalty_last_n=64"
        );
    }

    #[test]
    fn sampling_keys_appends_the_structured_output_keys_in_python_order() {
        // The bias, then the grammar, then the gprompt — the gprompt only when a grammar is sent.
        let mut bias = std::collections::BTreeMap::new();
        bias.insert(7i64, -100.0f64);
        let sampling = Sampling {
            temperature: Some(0.7),
            logit_bias: Some(bias),
            grammar: Some(serde_json::json!({ "kind": "json_object" })),
            gprompt: Some(19),
            ..Default::default()
        };
        assert_eq!(
            sampling_keys(&sampling).unwrap(),
            " temperature=0.7 logit_bias=7:-100 grammar={\"kind\":\"json_object\"} gprompt=19"
        );
        // With no grammar the gprompt is not sent, even when set.
        let sampling = Sampling {
            grammar: None,
            gprompt: Some(19),
            ..Default::default()
        };
        assert_eq!(sampling_keys(&sampling).unwrap(), "");
        // A gprompt of 0 or below is not a key (Python sends it only when > 0).
        let sampling = Sampling {
            grammar: Some(serde_json::json!({ "kind": "json_object" })),
            gprompt: Some(0),
            ..Default::default()
        };
        assert_eq!(
            sampling_keys(&sampling).unwrap(),
            " grammar={\"kind\":\"json_object\"}"
        );
    }

    #[test]
    fn sampling_keys_sends_the_logprobs_key_last() {
        // Check.test_gen_line in serve/tests/test_logprobs.py: unasked, the line is as before; asked,
        // ` logprobs=K` rides at the tail — after the bias and grammar keys, as in the Python.
        let base = Sampling {
            temperature: Some(0.7),
            ..Default::default()
        };
        assert_eq!(sampling_keys(&base).unwrap(), " temperature=0.7");
        // A None count is no key.
        let unasked = Sampling {
            logprobs: None,
            ..Default::default()
        };
        assert_eq!(sampling_keys(&unasked).unwrap(), "");
        assert_eq!(
            sampling_keys(&Sampling { logprobs: Some(4), ..Default::default() }).unwrap(),
            " logprobs=4"
        );
        // The key is last even beside the structured-output keys.
        let mut bias = BTreeMap::new();
        bias.insert(5, 1.0);
        let sampling = Sampling {
            logit_bias: Some(bias),
            grammar: Some(serde_json::json!({ "kind": "json_object" })),
            logprobs: Some(2),
            ..Default::default()
        };
        // The bias of 1.0 renders as `1` (Python's `.9g` trims the trailing zero).
        assert_eq!(
            sampling_keys(&sampling).unwrap(),
            " logit_bias=5:1 grammar={\"kind\":\"json_object\"} logprobs=2"
        );
    }

    #[test]
    fn sampling_keys_escapes_control_characters_in_the_grammar() {
        // The grammar JSON escapes its control characters (Python's ensure_ascii), so a GBNF text with
        // line breaks reaches the engine as `\n` pairs and the header line stays on one line.
        let sampling = Sampling {
            grammar: Some(serde_json::json!({ "kind": "gbnf", "bnf": "root ::= \"a\nb\"" })),
            ..Default::default()
        };
        let keys = sampling_keys(&sampling).unwrap();
        assert!(!keys.contains('\n'), "the escaped grammar kept the line intact: {keys}");
        // The line break sits between `a` and `b` in the GBNF text, so it arrives escaped as `a\nb`.
        assert!(keys.contains("a\\nb"), "the line break was escaped: {keys}");
    }

    #[test]
    fn check_keys_on_one_line_refuses_breaks_and_nul() {
        assert!(check_keys_on_one_line(" temperature=0.7").is_ok());
        assert_eq!(
            check_keys_on_one_line("a\nb").unwrap_err(),
            "engine sampling keys must not contain line breaks or NUL bytes"
        );
        assert!(check_keys_on_one_line("a\rb").is_err());
        assert!(check_keys_on_one_line("a\0b").is_err());
    }

    #[test]
    fn build_gent_payload_matches_the_python_wire_format() {
        let sampling = Sampling {
            temperature: Some(0.7),
            ..Default::default()
        };
        let body = "<|im_start|>user\nHello<|im_end|>";
        let plain = [(19usize, 24usize)];
        let cuts = [19usize, 24usize];
        let payload = build_gent_payload(4096, &sampling, body, &plain, &cuts, false).unwrap();
        assert_eq!(
            payload,
            format!("GENT 4096 temperature=0.7 {} plain=19:24 cut=19,24\n{body}", body.len())
        );
    }

    #[test]
    fn build_gent_payload_omits_empty_spans_and_adds_clip() {
        let body = "hi"; // 2 UTF-8 bytes
        let payload =
            build_gent_payload(8, &Sampling::default(), body, &[], &[], true).unwrap();
        assert_eq!(payload, "GENT 8 clip=1 2\nhi");
        // With clip off and no spans, the header is just the byte count.
        let payload =
            build_gent_payload(8, &Sampling::default(), body, &[], &[], false).unwrap();
        assert_eq!(payload, "GENT 8 2\nhi");
    }

    #[test]
    fn build_ids_payload_matches_the_python_gen_wire_format() {
        // An ids prompt with no sampling: `GEN <max_new> <ids>\n`.
        let payload = build_ids_payload(8, &Sampling::default(), &[1, 2, 3], None).unwrap();
        assert_eq!(payload, "GEN 8 1,2,3\n");
        // The sampling words go between the max_new and the ids, exactly as on a GENT line.
        let sampling = Sampling {
            temperature: Some(0.7),
            ..Default::default()
        };
        let payload = build_ids_payload(4096, &sampling, &[65, 66], None).unwrap();
        assert_eq!(payload, "GEN 4096 temperature=0.7 65,66\n");
    }

    #[test]
    fn build_ids_payload_carries_the_embeddings_handle_as_geni() {
        // An embeddings request: the handle goes between the sampling keys and the ids.
        let payload =
            build_ids_payload(8, &Sampling::default(), &[1, 2], Some("emb-42")).unwrap();
        assert_eq!(payload, "GENI 8 emb-42 1,2\n");
        // With sampling, the handle still follows the sampling words.
        let sampling = Sampling {
            temperature: Some(0.5),
            ..Default::default()
        };
        let payload = build_ids_payload(8, &sampling, &[7], Some("emb-42")).unwrap();
        assert_eq!(payload, "GENI 8 temperature=0.5 emb-42 7\n");
    }

    // -- DONE parsing -------------------------------------------------------

    #[test]
    fn parse_done_reads_the_core_fields() {
        let done = parse_done("DONE 42 17 123.4 567.8 length drafts=3");
        assert_eq!(done.generated, 42);
        assert_eq!(done.prompt_tokens, 17);
        assert_eq!(done.prompt_ms, 123.4);
        assert_eq!(done.decode_ms, 567.8);
        assert_eq!(done.finish, "length");
    }

    #[test]
    fn parse_done_tolerates_missing_fields() {
        let done = parse_done("DONE");
        assert_eq!(done, DoneInfo::default());
    }

    #[test]
    fn finish_reason_maps_only_length_to_length() {
        assert_eq!(finish_reason("length"), "length");
        assert_eq!(finish_reason("stop"), "stop");
        assert_eq!(finish_reason("cancel"), "stop");
        assert_eq!(finish_reason("error"), "stop");
    }

    // -----------------------------------------------------------------------
    // Hang suspects: reproduction tests.
    //
    // Each test drives the production `Engine` over a python3 engine double and
    // asserts the behaviour the Python reference has. On the current code the
    // suspect is real, so the test FAILS (it reproduces the hang); once the
    // defect is fixed the same assertion passes. Timeouts keep a genuine hang
    // from wedging the suite.
    // -----------------------------------------------------------------------

    /// Suspect 1: on a batched engine the first batched request calls `batch_run`
    /// (`engine.rs:2291`), which spawns `feed_run_batched` — the lifetime reader that
    /// locks `stdout_rx` (`engine.rs:1004`) and holds it for the engine's whole life.
    /// The chat path (`Engine::generate` -> `run_request`) locks `stdout_rx` too
    /// (`engine.rs:2855`), so it queues behind the lifetime reader and the chat request
    /// never yields an event: "one /v1/completions, then any /v1/chat/completions hangs
    /// forever." The design note at `engine.rs:623-625` ("no contention") holds only for
    /// the solo path, where `feed_run_stdout` releases stdout after each request. This
    /// needs `batch() > 0`; the deployment's engine reports no `batch_slots` word, so on
    /// it this is latent — but it is live on any batched engine.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn the_batched_lifetime_reader_holds_stdout_so_a_chat_request_waits() {
        let (double, _log) = batch_double(1, 100, 257);
        let engine = start(&double, &[], None, None, Arc::new(crate::logbuf::LogBuffer::new()), None)
            .await
            .expect("the batch-capable engine double starts and reports READY");
        assert!(
            engine.batch() > 0,
            "the engine reports batch slots, so a request takes the batched path"
        );

        // The first batched request's `batch_run()` spawns the lifetime reader, which locks
        // `stdout_rx` and drains it into the shared run for the engine's whole life.
        let _run = engine.batch_run();
        // Let the spawned reader task acquire `stdout_rx` before the chat request asks.
        tokio::time::sleep(Duration::from_millis(150)).await;

        // The chat path locks `stdout_rx` at `engine.rs:2855`. The lifetime reader holds it,
        // so `run_request` blocks and the request never yields a single event.
        let mut receiver = engine.generate("GENT 1 8\n");
        let outcome = tokio::time::timeout(Duration::from_millis(800), receiver.recv()).await;
        assert!(
            outcome.is_ok(),
            "REPRO suspect 1: the chat request should yield an event, but it hangs — \
             run_request is blocked on stdout_rx (engine.rs:2855), which the batched engine's \
             lifetime reader (feed_run_batched, engine.rs:1004) holds for the engine's whole life"
        );

        engine.shutdown().await;
    }

    /// Suspect 3: a client that leaves mid-generation does not stop the engine. `run_request`
    /// returns on the first send failure (`engine.rs:2872-2873`) "without touching the engine
    /// further" — it never calls `Engine::stop` (`engine.rs:2555`) — so the abandoned generation
    /// keeps running and the next request waits for it. Python's `gen.close()` STOPs the engine
    /// and drains it to the DONE (`service_core.rs:1114-1115`); the Rust port drops that step.
    /// The double logs every line its stdin receives, so the test checks directly whether a STOP
    /// was sent after the client left.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_client_that_leaves_mid_generation_does_not_stop_the_engine() {
        let stem = format!("basalt_stop_double_{}", std::process::id());
        let script_path = std::env::temp_dir().join(format!("{stem}.py"));
        let log_path = std::env::temp_dir().join(format!("{stem}.log"));
        let _ = std::fs::write(&log_path, "");
        // A solo engine that streams 200 tokens one every 50ms and logs every stdin line, so the
        // test can see whether the client leaving put a STOP on the engine's stdin.
        let script = format!(
            r#"#!/usr/bin/env python3
import sys
import threading
import time

print("INFO batch_slots=0", flush=True)
print("READY 4096 stop", flush=True)
LOG = "{log}"


def log_line(text):
    with open(LOG, "a") as handle:
        handle.write(text + "\n")


def generate():
    for i in range(200):
        print("T " + str(65 + i), flush=True)
        time.sleep(0.05)
    print("DONE 200 1 1.0 1.0 length 0 0 99", flush=True)


started = [False]
for raw in sys.stdin:
    line = raw.strip()
    log_line(line)
    if line == "QUIT":
        break
    if line and not started[0]:
        started[0] = True
        threading.Thread(target=generate, daemon=True).start()
"#,
            log = log_path.display()
        );
        std::fs::write(&script_path, script).expect("writes the stop double");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&script_path, std::fs::Permissions::from_mode(0o755))
                .expect("makes the stop double executable");
        }

        let engine =
            start(&script_path, &[], None, None, Arc::new(crate::logbuf::LogBuffer::new()), None)
                .await
                .expect("the stop double starts and reports READY");

        // Start a chat request, read its first token, then leave: drop the receiver.
        let mut receiver = engine.generate("GENT 1 200\n");
        let first = tokio::time::timeout(Duration::from_secs(3), receiver.recv())
            .await
            .expect("the first token arrives within the timeout")
            .expect("the request yields an event");
        assert!(
            matches!(first, GenEvent::Token(_)),
            "the request streams a token before the client leaves"
        );
        drop(receiver);

        // The engine keeps generating; give run_request a moment to notice the closed channel.
        tokio::time::sleep(Duration::from_millis(500)).await;

        let stdin_log = std::fs::read_to_string(&log_path).unwrap_or_default();
        assert!(
            stdin_log.lines().any(|line| line.trim() == "STOP"),
            "REPRO suspect 3: the client leaving should STOP the engine (Python's gen.close()), \
             but the engine's stdin never received a STOP — run_request returned without touching \
             the engine, so the next request waits for the abandoned generation. stdin saw: \
             {stdin_log:?}"
        );

        engine.shutdown().await;
    }

    /// Item 1 — the CONSEQUENCE of suspect 3, as the static review asked for it: request B must never
    /// receive request A's tokens. The test above checks the mechanism (a STOP reaches the engine's
    /// stdin when the client leaves); this checks the outcome the review named. A solo double answers
    /// each request with a reply keyed on the request's ordinal — the first answers `101..`, the second
    /// `201..` — and streams it slowly enough that the first is still mid-generation when the test
    /// drops its receiver. With the STOP-and-drain fix, the abandoned generation is drained to its DONE
    /// before `request_lock` is released, so the second request reads only its own reply; without the
    /// fix the second request would read the first's leftover tokens off stdout.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_later_request_never_receives_an_abandoned_earlier_requests_tokens() {
        let stem = format!("basalt_disconnect_leak_{}", std::process::id());
        let script_path = std::env::temp_dir().join(format!("{stem}.py"));
        // A solo engine double: each request is answered with `[ordinal*100 + 1, ...]` tokens, streamed
        // one every STEP seconds, and a STOP on stdin cuts the reply short (the fix sends it when the
        // client leaves). The first request is long, so it is still generating when the test drops its
        // receiver; later requests are short.
        let script = r#"#!/usr/bin/env python3
import queue
import sys
import threading
import time

STEP = 0.02
lines = queue.Queue()
stop = threading.Event()


def reader():
    for raw in sys.stdin:
        line = raw.strip()
        if line == "QUIT":
            lines.put(None)
            break
        if line == "STOP":
            stop.set()
        elif line:
            lines.put(line)
    lines.put(None)


threading.Thread(target=reader, daemon=True).start()
print("INFO batch_slots=0", flush=True)
print("READY 4096 stop", flush=True)

ordinal = 0
while True:
    line = lines.get()
    if line is None:
        break
    ordinal += 1
    stop.clear()
    base = ordinal * 100
    count = 8 if ordinal == 1 else 3
    for i in range(1, count + 1):
        if stop.is_set():
            break
        print("T " + str(base + i), flush=True)
        time.sleep(STEP)
    print("DONE " + str(count) + " 140 1.0 1.0 stop 0 0 0", flush=True)
"#;
        std::fs::write(&script_path, script).expect("writes the disconnect double");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&script_path, std::fs::Permissions::from_mode(0o755))
                .expect("makes the disconnect double executable");
        }

        let engine = start(
            &script_path,
            &[],
            None,
            None,
            Arc::new(crate::logbuf::LogBuffer::new()),
            None,
        )
        .await
        .expect("the disconnect double starts and reports READY");

        // Request A: read its first token, then leave (drop the receiver) mid-generation.
        let mut receiver_a = engine.generate("GENT 1 8\n");
        let first = tokio::time::timeout(Duration::from_secs(3), receiver_a.recv())
            .await
            .expect("A's first token arrives within the timeout")
            .expect("A yields an event");
        assert!(
            matches!(first, GenEvent::Token(101)),
            "A's first token is A's own (101), got {first:?}"
        );
        drop(receiver_a);

        // Request B: started while A's abandoned generation is still being drained. B's run blocks on
        // `request_lock`, which A holds until its drain finishes, so no explicit wait is needed — B can
        // only begin reading stdout once A has consumed everything A left behind.
        let mut receiver_b = engine.generate("GENT 2 8\n");
        let mut b_tokens: Vec<u32> = Vec::new();
        loop {
            let event = tokio::time::timeout(Duration::from_secs(5), receiver_b.recv())
                .await
                .expect("B completes within the timeout")
                .expect("B yields an event");
            match event {
                GenEvent::Token(id) => b_tokens.push(id),
                GenEvent::Done(_) => break,
                GenEvent::Err(message) => panic!("B failed: {message}"),
            }
        }

        assert!(
            b_tokens.iter().all(|&id| (201..=203).contains(&id)),
            "B never receives A's tokens: B got {b_tokens:?}, expected only 201..=203"
        );
        assert_eq!(
            b_tokens,
            vec![201u32, 202, 203],
            "B receives its own complete reply"
        );

        engine.shutdown().await;
    }
}