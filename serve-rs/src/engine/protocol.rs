#[allow(unused_imports)]
use super::*;

/// mirrors `ENGINE_READY_S` in `serve/engine/process.py`.
pub(super) const READY_TIMEOUT: Duration = Duration::from_secs(900);

/// How long the engine gets to end after a QUIT before it is left to be reaped. Mirrors `QUIT_S`.
pub(super) const QUIT_TIMEOUT: Duration = Duration::from_secs(20);

/// How long `_abort_start` gives a child that never came up to exit (the `proc.wait(timeout=5)`
/// of `process.py:460`).
pub(super) const ABORT_START_TIMEOUT: Duration = Duration::from_secs(5);

/// How long `restart` waits for a failed start's child to exit before blaming a still-releasing
/// engine (the `proc.wait(timeout=60)` of `process.py:683`).
pub(super) const EXIT_WAIT_TIMEOUT: Duration = Duration::from_secs(60);

/// How long `exit_code` waits for an engine that is still running (the `proc.wait(timeout=5)` of
/// `process.py:624`): a child that outlives it reads `None`, as Python's does.
pub(super) const EXIT_CODE_TIMEOUT: Duration = Duration::from_secs(5);

/// Python's `RESTART_RETRY_S` (`process.py:658`): the seconds between `restart()` tries, for the
/// GPU/RAM the dead engine holds to be released. The engine carries it as a field so a test can
/// shorten it, exactly as Python's lifecycle tests patch the class attribute.
pub(super) const RESTART_RETRY_S: f64 = 15.0;

/// Python's `restart(tries=3)` default (`process.py:660`): the start-up attempts a restart makes
/// when the caller states none.
pub(super) const RESTART_TRIES: i64 = 3;

/// Prefix the engine prints on its informational fact lines.
pub(super) const INFO_PREFIX: &str = "INFO ";
/// The line that ends start-up and carries the context size.
pub(super) const READY_KEYWORD: &str = "READY";
/// Prefix of the line reporting whether the in-engine encoder reads video.
pub(super) const VIDEO_PREFIX: &str = "VIDEO ";
/// The token that marks an engine as honouring STOP mid-request.
pub(super) const STOP_TOKEN: &str = "stop";
/// The command that asks the engine to end.
pub(super) const QUIT_COMMAND: &str = "QUIT\n";
/// The command that asks the engine to end the request in flight.
#[allow(dead_code)] // old direct-engine path, replaced by the prepare/run seams; regression tests still exercise it.
pub(super) const STOP_COMMAND: &str = "STOP\n";

/// The silence allowance, seconds: how long a request waits for the engine's next line before the
/// server ends a silent engine. Mirrors `ENGINE_SILENCE_S` in `serve/engine/process.py` (300.0); `0.0`
/// waits forever, so a real allowance keeps a wedged engine from holding a request open indefinitely.
pub(super) const ENGINE_SILENCE_S: f64 = 300.0;

/// How many parsed lines the engine's stdout task may queue ahead of the reader.
pub(super) const ENGINE_LINE_CHANNEL_CAPACITY: usize = 64;

/// The penalty window reported for a request that sets a penalty but no `penalty_last_n`. Mirrors
/// `PENALTY_LAST_N_DEFAULT` in `serve/engine/process.py` (llama.cpp's default).
pub(super) const PENALTY_LAST_N_DEFAULT: i64 = 64;

/// Prefix of a token line (`T <id>`).
#[allow(dead_code)] // old direct-engine path, replaced by the prepare/run seams; regression tests still exercise it.
pub(super) const TOKEN_PREFIX: &str = "T ";
/// The keyword that ends a generation successfully (`DONE ...`).
pub(super) const DONE_KEYWORD: &str = "DONE";
/// The keyword that ends a generation with an error (`ERR ...`).
pub(super) const ERR_KEYWORD: &str = "ERR";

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
pub(super) fn parse_line(line: &str) -> EngineLine {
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
pub(super) fn check_keys_on_one_line(out: &str) -> Result<(), String> {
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
