#[allow(unused_imports)]
use super::*;

// ---------------------------------------------------------------------------
// The image/video encoder commands and reply collection
// (`process_control.py`'s `_enc_path`, `encode_images`, `encode_video`, `_encode`)
// ---------------------------------------------------------------------------

/// The default encode timeout, seconds (Python's `EngineControl.ENC_TIMEOUT_S`).
pub const ENC_TIMEOUT_S: f64 = 300.0;
/// The floor on one line wait while collecting encode replies (Python's `max(0.1, ...)`).
pub(crate) const ENC_WAIT_FLOOR_S: f64 = 0.1;
/// The prefix the engine's encoder answers with on success (Python's `"ENC OK "`).
pub(super) const ENC_OK_PREFIX: &str = "ENC OK ";
/// The prefix the engine's encoder answers with on refusal (Python's `"ENC ERR"`).
pub(super) const ENC_ERR_PREFIX: &str = "ENC ERR";

/// Keep simple paths and quote path fields that the engine would split.
///
/// Python's `process_control._enc_path`: a path carrying whitespace or a double quote is wrapped in
/// quotes with its backslashes doubled and quotes backslash-escaped, so the engine's whitespace line
/// split keeps it one field; a path carrying CR, LF or NUL cannot ride a line and is refused. This is
/// the engine's in-process encoder, so the refusal names *image* encoder paths — deliberately not
/// `vision.rs`'s `enc_path` (the sidecar's, whose wording differs).
pub fn enc_path(path: &Path) -> Result<String, String> {
    let text = path.to_str().ok_or("image encoder paths must be text")?;
    if text.contains('\r') || text.contains('\n') || text.contains('\0') {
        return Err("image encoder paths cannot contain CR, LF or NUL".to_string());
    }
    if !text.chars().any(|ch| ch.is_whitespace() || ch == '"') {
        return Ok(text.to_string());
    }
    let mut quoted = String::with_capacity(text.len() + 2);
    quoted.push('"');
    for ch in text.chars() {
        match ch {
            '\\' => quoted.push_str("\\\\"),
            '"' => quoted.push_str("\\\""),
            other => quoted.push(other),
        }
    }
    quoted.push('"');
    Ok(quoted)
}

/// The batch image-encoder command (Python's `encode_images` command construction).
///
/// `register` selects `ENCM ` (the engine retains the images as media handles) over `ENC `. Each job
/// contributes a space-separated `<image> <output>` field pair; a path the engine would split carries
/// its [`enc_path`] form.
pub fn encode_images_command(jobs: &[(PathBuf, PathBuf)], register: bool) -> Result<String, String> {
    let prefix = if register { "ENCM " } else { "ENC " };
    let mut fields = Vec::with_capacity(jobs.len());
    for (image, out) in jobs {
        fields.push(format!("{} {}", enc_path(image)?, enc_path(out)?));
    }
    Ok(format!("{prefix}{}", fields.join(" ")))
}

/// The video-encoder command (Python's `encode_video`).
///
/// The trailing whitespace is stripped, so an empty `words` leaves no trailing space (Python's
/// `.rstrip()`).
pub fn encode_video_command(video: &Path, out: &Path, words: &str) -> Result<String, String> {
    Ok(format!("ENCV {} {} {}", enc_path(video)?, enc_path(out)?, words)
        .trim_end()
        .to_string())
}

/// What collecting the engine's encode replies produced.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EncodeOutcome {
    /// The engine answered: the encoder's `OK ...` line per job, in order — the engine's `ENC OK ...`
    /// line minus its `ENC ` prefix, matching the sidecar's `OK ...` shape.
    Replied(Vec<String>),
    /// The engine refused the encode (its `ENC ERR ...` line); carries the message.
    Refused(String),
    /// The engine died: it was not running, ended, or did not answer the command in time.
    Died(String),
}

/// One line of the engine's encoder reply, classified against the `ENC OK `/`ENC ERR` wire format.
///
/// Shared by [`collect_encode_replies`] and the production engine bridge in `engine.rs`, so the wire
/// format lives in one place. [`EncodeLine::Answer`] carries the encoder's payload — the engine's
/// `ENC OK ...` line minus its `ENC ` prefix, so the caller rebuilds the encoder's own `OK ...` line;
/// [`EncodeLine::Refusal`] carries the reason after `ENC ERR`, the generic refusal when the line
/// carried none.
pub(crate) enum EncodeLine {
    Answer(String),
    Refusal(String),
    Noise,
}

/// Classify one engine reply line (the reply matching inside Python's `EngineControl._encode`).
pub(crate) fn classify_encode_line(line: &str) -> EncodeLine {
    let line = line.trim();
    if let Some(rest) = line.strip_prefix(ENC_ERR_PREFIX) {
        // Python: `line[8:].strip() or "the engine refused it"` — the reason after the "ENC ERR "
        // prefix, the generic refusal when the line carried none.
        let reason = rest.trim();
        let reason = if reason.is_empty() { "the engine refused it" } else { reason };
        return EncodeLine::Refusal(reason.to_string());
    }
    if let Some(payload) = line.strip_prefix(ENC_OK_PREFIX) {
        // Python collects `line[4:]`: the encoder's "OK ..." line, the engine's minus "ENC ".
        return EncodeLine::Answer(payload.to_string());
    }
    EncodeLine::Noise
}

/// The reply-collection loop of Python's `EngineControl._encode`: wait for `replies` `ENC OK ` lines.
///
/// The engine's refusal (`ENC ERR`) comes back as [`EncodeOutcome::Refused`]; the engine ending (its
/// EOF sentinel) or not answering within `timeout` comes back as [`EncodeOutcome::Died`], the latter
/// first calling `retire` with the timeout's reason (Python's `_retire`: a late reply leaves the
/// command stream unsafe to reuse, so the child is ended now). A line that is neither an answer nor a
/// refusal is transport noise: ignored, unless the deadline has passed by the time it arrives, then it
/// retires too.
///
/// The alive check, the stdin write and the batch-slot control turn are the caller's (the engine's IO
/// shell); this is the pure waiting half, over the same [`LineQueue`] seam the pump uses.
pub fn collect_encode_replies<Q: LineQueue, N: Fn() -> f64, R: FnMut(String)>(
    lines: &mut Q,
    replies: usize,
    what: &str,
    timeout: f64,
    now: &N,
    retire: &mut R,
) -> EncodeOutcome {
    let deadline = now() + timeout;
    let mut got = Vec::with_capacity(replies);
    while got.len() < replies {
        let wait = (deadline - now()).max(ENC_WAIT_FLOOR_S);
        let line = match lines.get(wait) {
            Ok(Some(line)) => line,
            Ok(None) => return EncodeOutcome::Died("the engine ended".to_string()),
            Err(QueueEmpty) => {
                retire(format!("the {what} command timed out"));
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
                if now() > deadline {
                    retire(format!("the {what} command timed out"));
                    return EncodeOutcome::Died(format!(
                        "the engine did not answer the {what} command"
                    ));
                }
            }
        }
    }
    EncodeOutcome::Replied(got)
}
