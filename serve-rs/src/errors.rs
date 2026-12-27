//! The errors a request can end on: the engine's coded `ERR` text classified into the exception
//! the server raises, and the context refusals the API-specific messages are worded from.
//!
//! Mirrors `serve/engine/errors.py` (its coded-ERR parser) and the error half of
//! `serve/prompt.py` (`ContextOverflow` and its constructors). Python's exception hierarchy
//! becomes [`RequestError`]: `ValueError` (the request's fault, a 400) splits into `Client`,
//! `KvRoom` and `Overflow`; `EngineError` (the engine's own failure, a 500) stays one variant.
//! The handler (p4-handler) maps the variants to statuses. The lifecycle exceptions of `errors.py`
//! (EngineDied, EngineStartError, EngineStarting, ServerStarting, ModelUnavailable, ModelBusy,
//! EngineSilent, ClientGone, EngineStuck, WakeBlocked, GpuBusy, ServerPaused, QueueFull,
//! QueueTimeout) are the [`ServerFailure`] family below: the server-side (not the request's) side
//! of the split. The Router raises them and the handler maps each variant to its status; they
//! landed with p4-router-service, the first large raiser. `engine_solo.rs` keeps its narrower
//! [`crate::engine_solo::SoloFailure`] for a solo run's own ending.
#![allow(dead_code)] // TODO(p4-handler): the handler maps these to 400/500; anthropic_text serves /v1/messages.

/// The ERR codes the engine gives a machine-readable form: `ERR <code> key=N ...: <message>`.
pub const ERR_CODES: [&str; 3] = ["context_overflow", "context_no_room", "context_kv_room"];

/// The engine's exit code for a start it refused for its settings (what was asked does not fit):
/// the same flags are refused again, so the start is not retried
/// (include/basalt/core/start_refusal.hpp kExitSettingsRefused).
pub const SETTINGS_REFUSED_EXIT: i32 = 78;

/// The engine rejects `prompt + max_new + CTX_SLACK > context` (prompt.py's `CTX_SLACK`).
/// `openai.rs` carries its own copy for the max-tokens default; this is the one the context
/// refusals below compute with.
pub const CTX_SLACK: i64 = 8;

/// (code, fields, message) of an ERR text (the line without `ERR `): the code and integer fields
/// of a coded error, else (None, {}, text).
///
/// Mirrors `split_err` in `serve/engine/errors.py`. The fields keep their word order; a field
/// whose value is not an integer turns the whole text into a plain message, as Python's does.
/// Values beyond `i64` are unreachable in practice (token and byte counts) and take the
/// plain-message path too.
pub fn split_err(text: &str) -> (Option<String>, Vec<(String, i64)>, String) {
    let (head, message) = match text.split_once(": ") {
        Some((head, message)) => (head, message),
        None => return (None, Vec::new(), text.to_string()),
    };
    let words: Vec<&str> = head.split_whitespace().collect();
    if words.len() > 1 && ERR_CODES.contains(&words[0]) {
        let mut fields: Vec<(String, i64)> = Vec::new();
        for &word in &words[1..] {
            // Python's `k, _, v = word.partition("=")`: a word without `=` leaves v empty, and
            // an empty value is not an integer, so the whole text stays a plain message.
            let (key, value) = word.split_once('=').unwrap_or((word, ""));
            let digits = value.trim_start_matches('-');
            let number = if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
                value.parse::<i64>().ok()
            } else {
                None
            };
            match number {
                Some(number) => fields.push((key.to_string(), number)),
                None => return (None, Vec::new(), text.to_string()),
            }
        }
        return (Some(words[0].to_string()), fields, message.to_string());
    }
    (None, Vec::new(), text.to_string())
}

/// What a request's ERR text resolves to — Python's `request_err` return value as an enum.
///
/// `Client` is Python's `ValueError` (the request's fault: a 400), `KvRoom` its `KvRoomRefused`
/// (a 400 worded as a prompt over the context, counted apart as `basalt_kv_refused_total`),
/// `Overflow` its `ContextOverflow` (a 400 carrying the counts the API messages need), and
/// `Engine` its `EngineError` (the engine failed the request for a reason of its own: a 500).
#[derive(Clone, Debug, PartialEq)]
pub enum RequestError {
    Client(String),
    KvRoom(String),
    Overflow(ContextOverflow),
    Engine(String),
}

impl RequestError {
    /// The message the client sees — Python's `str(exception)`.
    pub fn message(&self) -> &str {
        match self {
            RequestError::Client(message)
            | RequestError::KvRoom(message)
            | RequestError::Engine(message) => message,
            RequestError::Overflow(overflow) => &overflow.message,
        }
    }

    /// True for the engine's own failure (a 500); the other variants are the request's fault (400s).
    pub fn is_engine(&self) -> bool {
        matches!(self, RequestError::Engine(_))
    }
}

/// A context refusal with the counts the API-specific error messages need (prompt.py's
/// `ContextOverflow`).
#[derive(Clone, Debug, PartialEq)]
pub struct ContextOverflow {
    pub message: String,
    pub prompt: i64,
    pub context: i64,
    pub max_new: Option<i64>,
}

impl ContextOverflow {
    /// Anthropic's own wording first, the server's after it (`anthropic_text`).
    pub fn anthropic_text(&self) -> String {
        let maximum = self.context - CTX_SLACK - 1;
        if self.max_new.is_none() || self.prompt > maximum {
            format!(
                "prompt is too long: {} tokens > {} maximum; {}",
                self.prompt, maximum, self.message
            )
        } else {
            format!(
                "input length and `max_tokens` exceed context limit: {} + {} > {}; {}",
                self.prompt,
                self.max_new.unwrap_or_default(),
                self.context - CTX_SLACK,
                self.message
            )
        }
    }
}

/// prompt.py's `room_error`: a prompt with no room to answer at all.
pub fn room_error(n: i64, ctx: i64) -> ContextOverflow {
    ContextOverflow {
        message: format!(
            "request exceeds the context window: prompt ({n} tokens) leaves no room to answer in the context ({ctx}); requests are never truncated"
        ),
        prompt: n,
        context: ctx,
        max_new: None,
    }
}

/// prompt.py's `overflow_error`: a prompt plus an answer cap that does not fit, naming the room
/// left and the flag that shortens the cap to it.
pub fn overflow_error(n: i64, max_new: i64, ctx: i64) -> ContextOverflow {
    let room = ctx - CTX_SLACK - n;
    ContextOverflow {
        message: format!(
            "request exceeds the context window: prompt ({n} tokens) + max tokens ({max_new}) exceeds the context ({ctx}); requests are never truncated. Send a smaller max_tokens (at most {} here), or start the server with --fit-max-tokens (or set \"fit-max-tokens\": true in the \"engine\" section or a model entry of the --config file) to shorten it to the room left",
            room.max(0)
        ),
        prompt: n,
        context: ctx,
        max_new: Some(max_new),
    }
}

/// prompt.py's `kv_room_error`: the engine's message is the prompt's tokens and the KV pool's
/// reason; the server's words wrap it as a prompt over the context.
pub fn kv_room_error(message: &str) -> RequestError {
    RequestError::KvRoom(format!(
        "request exceeds the context window: {message}; requests are never truncated"
    ))
}

/// The server-side lifecycle failures: the `RuntimeError`/`Exception` family of
/// `serve/engine/errors.py`. The Router raises these and the handler (p4-handler) maps each
/// variant to its HTTP status; the load/unload paths catch the [`ServerFailure::EngineDied`]
/// family. They are the server's (not the request's) side of the split — the `ValueError` family
/// (`KvRoomRefused`, `EngineError`) is [`RequestError`], and Python code that catches
/// `(ValueError, EngineDied)` matches both here.
///
/// Python's subclass relations are flattened: `EngineStartError` and `EngineSilent` subclass
/// `EngineDied`, and `ServerStarting` subclasses `EngineStarting`.
/// [`ServerFailure::is_engine_death`] and [`ServerFailure::is_engine_starting`] answer Python's
/// `isinstance` checks against those bases, so the `except (EngineDied, EngineStuck)` clauses and
/// the restart-hint wording port without re-deriving the hierarchy.
#[derive(Clone, Debug, PartialEq)]
pub enum ServerFailure {
    /// `EngineDied`: the engine process ended mid-request.
    EngineDied(String),
    /// `EngineStartError`: the engine ended before READY; the message is its error lines, else its
    /// last log line. `log` is the engine log the server prints once; `shown` records that it did.
    EngineStartError { message: String, log: Option<String>, shown: bool },
    /// `EngineSilent`: the engine was silent too long (or ignored a STOP) and the server ended it.
    EngineSilent(String),
    /// `EngineStarting`: the engine has not said READY yet, so there is no context size to plan with.
    EngineStarting(String),
    /// `ServerStarting`: the server is up but still checking its models (a 503 with Retry-After).
    ServerStarting(String),
    /// `ModelUnavailable`: the model's start-up checks failed, so the server never registered it.
    ModelUnavailable(String),
    /// `ModelBusy`: a model control was refused because requests are active or queued.
    ModelBusy(String),
    /// `ClientGone`: the client left while its request waited for its model's turn.
    ClientGone(String),
    /// `EngineStuck`: the engine survived QUIT, terminate and kill.
    EngineStuck(String),
    /// `WakeBlocked`: a sleeping engine cannot wake yet; the VRAM its state needs is not free.
    WakeBlocked(String),
    /// `GpuBusy`: the model is unloaded and free VRAM is below min_free_vram_mib.
    GpuBusy(String),
    /// `ServerPaused`: the server is paused (POST /pause), so this request is refused (a 503).
    ServerPaused(String),
    /// `QueueFull`: the router's queue holds `max-queue` waiting requests already (a 429).
    QueueFull(String),
    /// `QueueTimeout`: the request waited `queue-timeout` for its model's turn (a 503).
    QueueTimeout(String),
}

impl ServerFailure {
    /// The message the client sees — Python's `str(exception)`.
    pub fn message(&self) -> &str {
        match self {
            ServerFailure::EngineDied(m)
            | ServerFailure::EngineSilent(m)
            | ServerFailure::EngineStarting(m)
            | ServerFailure::ServerStarting(m)
            | ServerFailure::ModelUnavailable(m)
            | ServerFailure::ModelBusy(m)
            | ServerFailure::ClientGone(m)
            | ServerFailure::EngineStuck(m)
            | ServerFailure::WakeBlocked(m)
            | ServerFailure::GpuBusy(m)
            | ServerFailure::ServerPaused(m)
            | ServerFailure::QueueFull(m)
            | ServerFailure::QueueTimeout(m) => m,
            ServerFailure::EngineStartError { message, .. } => message,
        }
    }

    /// Python's `isinstance(e, EngineDied)`: `EngineStartError` and `EngineSilent` are subclasses,
    /// so the load/unload `except (EngineDied, ...)` clauses and the restart hint cover them too.
    pub fn is_engine_death(&self) -> bool {
        matches!(
            self,
            ServerFailure::EngineDied(_)
                | ServerFailure::EngineStartError { .. }
                | ServerFailure::EngineSilent(_)
        )
    }

    /// Python's `isinstance(e, EngineStarting)`: `ServerStarting` is a subclass.
    pub fn is_engine_starting(&self) -> bool {
        matches!(self, ServerFailure::EngineStarting(_) | ServerFailure::ServerStarting(_))
    }

    /// Python's `getattr(e, "shown", False)`: only `EngineStartError` carries it, and only a start
    /// the server already printed counts, so the swap does not print the same engine error twice.
    pub fn shown(&self) -> bool {
        matches!(self, ServerFailure::EngineStartError { shown: true, .. })
    }

    /// The engine log of an `EngineStartError` (Python's `e.log`), else None.
    pub fn log(&self) -> Option<&str> {
        match self {
            ServerFailure::EngineStartError { log: Some(log), .. } => Some(log),
            _ => None,
        }
    }
}

/// Python's `ModelBusy("a request is running or queued")`: the message a busy model control
/// refuses with — the `/v1/load` family's FIFO and status checks (handler.py:694, 698) and the
/// busy unload's 409 (handler.py:685) all raise it worded this way.
pub const MODEL_BUSY_MESSAGE: &str = "a request is running or queued";

/// Python's `str(exception)`: the message the client sees.
impl std::fmt::Display for ServerFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.message())
    }
}

/// The control commands' failures (`/v1/vram`, `/v1/trim`, `/v1/trace`, `/v1/cache/clear`):
/// Python's `ValueError` family (the engine cannot do it, or refuses — a 409), `TimeoutError`
/// (no answer — a 504), and the `EngineDied` family (the engine ended mid-command — a 503).
/// The handler maps each variant to its status; the router's `except (ValueError, EngineDied)`
/// and `except (ValueError, EngineDied, TimeoutError)` clauses match the predicates here.
#[derive(Clone, Debug, PartialEq)]
pub enum ControlFailure {
    /// Python's `ValueError`: the engine cannot do it, or refuses.
    Refused(String),
    /// Python's `RamShort` (a `ValueError` subclass): the RAM check's refusal to hold a sleeping
    /// engine's GPU state, carrying its numbers (`ram_free_mib`/`state_mib`/`keep_mib`). Python's
    /// sleep refusal reads them off the exception (`getattr(e, "fields", {})`) and words the
    /// outcome's reason itself; this variant is what the engine's sleep seam raises for it.
    Ram(crate::service_core::RamShort),
    /// Python's `TimeoutError`: the engine did not answer the command.
    Timeout(String),
    /// Python's `EngineDied` family: the engine ended mid-command.
    Engine(ServerFailure),
}

impl ControlFailure {
    /// The message the client sees — Python's `str(exception)`.
    pub fn message(&self) -> String {
        match self {
            ControlFailure::Refused(message) | ControlFailure::Timeout(message) => message.clone(),
            // Python's `str(RamShort)`: the numbers it carries.
            ControlFailure::Ram(ram) => ram.to_string(),
            ControlFailure::Engine(failure) => failure.message().to_string(),
        }
    }

    /// Python's `except (ValueError, EngineDied)`: the refusal and the engine-death family
    /// (`EngineStartError`/`EngineSilent` are `EngineDied` subclasses; `EngineStuck` is not).
    /// A timeout is not caught there, so it rides out of the router's fan-out.
    pub fn is_refused_or_death(&self) -> bool {
        match self {
            ControlFailure::Refused(_) | ControlFailure::Ram(_) => true,
            ControlFailure::Engine(failure) => failure.is_engine_death(),
            ControlFailure::Timeout(_) => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const OVERFLOW: &str = "context_overflow prompt=5000 max_new=20 context=4096: prompt (5000 tokens) + max_new (20) exceeds the context (4096)";
    const NO_ROOM: &str = "context_no_room prompt=4090 context=4096: prompt (4090 tokens) leaves no room to answer in the context (4096)";

    fn fields(pairs: &[(&str, i64)]) -> Vec<(String, i64)> {
        pairs.iter().map(|(k, v)| (k.to_string(), *v)).collect()
    }

    #[test]
    fn the_code_and_fields_split_from_the_message() {
        assert_eq!(
            split_err(OVERFLOW),
            (
                Some("context_overflow".to_string()),
                fields(&[("prompt", 5000), ("max_new", 20), ("context", 4096)]),
                "prompt (5000 tokens) + max_new (20) exceeds the context (4096)".to_string()
            )
        );
        let (code, parsed, _) = split_err(NO_ROOM);
        assert_eq!(
            (code, parsed),
            (
                Some("context_no_room".to_string()),
                fields(&[("prompt", 4090), ("context", 4096)])
            )
        );
    }

    #[test]
    fn other_errors_are_whole_messages() {
        for text in [
            "ppl: text only",
            "sampling temperature: bad",
            "context_overflow: no fields",
            "context_overflow x=y: z",
        ] {
            assert_eq!(split_err(text), (None, Vec::new(), text.to_string()), "{text}");
        }
    }

    #[test]
    fn a_field_that_is_not_an_integer_leaves_the_text_whole() {
        assert_eq!(
            split_err("context_overflow prompt=5k max_new=20 context=4096: m"),
            (None, Vec::new(), "context_overflow prompt=5k max_new=20 context=4096: m".to_string())
        );
    }

    #[test]
    fn a_single_integer_field_is_still_a_coded_error() {
        // Python's split_err only requires `len(words) > 1`, so a code carrying one integer field
        // parses; the message is everything after the first ": ".
        assert_eq!(
            split_err("context_overflow prompt=5000: m"),
            (
                Some("context_overflow".to_string()),
                fields(&[("prompt", 5000)]),
                "m".to_string()
            )
        );
    }

    #[test]
    fn the_context_refusals_carry_their_counts_and_words() {
        let room = room_error(4090, 4096);
        assert_eq!(room.message, "request exceeds the context window: prompt (4090 tokens) leaves no room to answer in the context (4096); requests are never truncated");
        assert_eq!((room.prompt, room.context, room.max_new), (4090, 4096, None));

        let over = overflow_error(5000, 20, 4096);
        assert_eq!((over.prompt, over.context, over.max_new), (5000, 4096, Some(20)));
        assert!(over.message.starts_with("request exceeds the context window: prompt (5000 tokens) + max tokens (20) exceeds the context (4096); requests are never truncated. Send a smaller max_tokens (at most 0 here)"), "{}", over.message);

        let fitted = overflow_error(100, 20, 4096);
        assert!(fitted.message.contains("(at most 3988 here)"), "{}", fitted.message);

        let kv = kv_room_error("the pool has no room");
        assert!(matches!(kv, RequestError::KvRoom(_)));
        assert_eq!(kv.message(), "request exceeds the context window: the pool has no room; requests are never truncated");
    }

    #[test]
    fn anthropic_text_puts_its_own_wording_first() {
        let over = ContextOverflow {
            message: "too long".to_string(),
            prompt: 5000,
            context: 4096,
            max_new: Some(20),
        };
        assert_eq!(
            over.anthropic_text(),
            "prompt is too long: 5000 tokens > 4087 maximum; too long"
        );

        let fitted = ContextOverflow {
            message: "exceeds".to_string(),
            prompt: 100,
            context: 4096,
            max_new: Some(20),
        };
        assert_eq!(
            fitted.anthropic_text(),
            "input length and `max_tokens` exceed context limit: 100 + 20 > 4088; exceeds"
        );

        let uncapped = ContextOverflow {
            message: "too long".to_string(),
            prompt: 100,
            context: 4096,
            max_new: None,
        };
        assert!(uncapped.anthropic_text().starts_with("prompt is too long: 100 tokens > 4087 maximum;"));
    }

    #[test]
    fn the_request_error_variants_expose_their_message() {
        assert_eq!(RequestError::Client("a".into()).message(), "a");
        assert_eq!(RequestError::Engine("b".into()).message(), "b");
        assert!(!RequestError::Client("a".into()).is_engine());
        assert!(RequestError::Engine("b".into()).is_engine());
        assert_eq!(
            RequestError::Overflow(room_error(1, 2)).message(),
            room_error(1, 2).message
        );
    }

    #[test]
    fn the_lifecycle_family_carries_its_message_and_classifications() {
        // message() is each variant's message — Python's str(exception).
        assert_eq!(ServerFailure::EngineDied("gone".into()).message(), "gone");
        assert_eq!(ServerFailure::EngineSilent("quiet".into()).message(), "quiet");
        assert_eq!(ServerFailure::QueueFull("full".into()).message(), "full");
        assert_eq!(ServerFailure::ServerPaused("paused".into()).message(), "paused");
        let start = ServerFailure::EngineStartError {
            message: "no room".into(),
            log: Some("/x/engine.log".into()),
            shown: false,
        };
        assert_eq!(start.message(), "no room");
        assert_eq!(start.log(), Some("/x/engine.log"));
        assert!(!start.shown());

        // Python's isinstance(e, EngineDied): EngineStartError and EngineSilent are subclasses.
        assert!(ServerFailure::EngineDied("x".into()).is_engine_death());
        assert!(start.is_engine_death());
        assert!(ServerFailure::EngineSilent("x".into()).is_engine_death());
        assert!(!ServerFailure::EngineStuck("x".into()).is_engine_death());
        assert!(!ServerFailure::GpuBusy("x".into()).is_engine_death());
        assert!(!ServerFailure::QueueTimeout("x".into()).is_engine_death());

        // Python's isinstance(e, EngineStarting): ServerStarting is a subclass.
        assert!(ServerFailure::EngineStarting("x".into()).is_engine_starting());
        assert!(ServerFailure::ServerStarting("x".into()).is_engine_starting());
        assert!(!ServerFailure::EngineDied("x".into()).is_engine_starting());

        // shown() reflects the flag, and only EngineStartError carries it or a log.
        let shown = ServerFailure::EngineStartError { message: "m".into(), log: None, shown: true };
        assert!(shown.shown());
        assert_eq!(shown.log(), None);
        assert!(!ServerFailure::EngineDied("m".into()).shown());
    }

    #[test]
    fn the_control_failure_families_carry_their_messages_and_catch_sets() {
        // message() is each family's message — Python's str(exception).
        assert_eq!(ControlFailure::Refused("no".into()).message(), "no");
        assert_eq!(ControlFailure::Timeout("slow".into()).message(), "slow");
        assert_eq!(ControlFailure::Engine(ServerFailure::EngineDied("gone".into())).message(), "gone");

        // Python's `except (ValueError, EngineDied)`: the refusal and the engine-death family
        // (EngineStartError/EngineSilent are EngineDied subclasses; EngineStuck is not).
        assert!(ControlFailure::Refused("no".into()).is_refused_or_death());
        assert!(ControlFailure::Engine(ServerFailure::EngineDied("gone".into())).is_refused_or_death());
        assert!(ControlFailure::Engine(ServerFailure::EngineSilent("quiet".into())).is_refused_or_death());
        assert!(
            ControlFailure::Engine(ServerFailure::EngineStartError {
                message: "m".into(),
                log: None,
                shown: false,
            })
            .is_refused_or_death()
        );
        assert!(!ControlFailure::Engine(ServerFailure::EngineStuck("stuck".into())).is_refused_or_death());
        // A timeout is not caught there: it rides out of the router's fan-out.
        assert!(!ControlFailure::Timeout("slow".into()).is_refused_or_death());
    }
}