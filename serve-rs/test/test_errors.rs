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
