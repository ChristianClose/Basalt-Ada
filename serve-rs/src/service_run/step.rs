#[allow(unused_imports)]
use super::*;

// ---------------------------------------------------------------------------
// The per-pass mutable state the engine's emit closure drives.
// ---------------------------------------------------------------------------

/// The state one engine pass mutuates through its [`SoloYield`] callback: the per-pass counters and
/// flags, the reply objects the per-token loop drives (parser, detokenizer, stop matcher, held tool
/// markup, logprob channels, thinking watch), and the per-request references they hang off. Python
/// holds these as plain locals of `run`; the callback-driven port groups them so the closure can
/// borrow them mutably for the duration of the pass. [`ServiceCore::run`] snapshots the owned flags
/// out and drops the struct before the post-pass logic, which then uses the originals directly.
pub(super) struct PassLoop<'a, T: DetokSource> {
    // per-pass snapshots (copies)
    pub(super) n: i64,
    pub(super) n_pass0: i64,
    pub(super) last_print: f64,
    pub(super) last_out: f64,
    pub(super) len_ids: i64,
    /// The generation `engine.last` had before the request; a differing generation means a run
    /// rebound it (Python's `run_last is not engine_last0`).
    pub(super) engine_last0_gen: u64,
    /// The generation `engine.last` had before THIS pass (Python's `pass_last0`), for the freshness
    /// check the budget block's `pass_effective` makes.
    pub(super) pass_last0_gen: u64,
    /// Cached once `reused` has been recorded into `st`, avoiding a mutex lock on every subsequent token.
    pub(super) reused_recorded: bool,
    /// Whether the thinking phase already stopped this pass (Python's `phase_stopped`).
    pub(super) phase_stopped: bool,
    /// Whether this pass runs under an engine-imposed token cap (Python's `capped`).
    pub(super) capped: bool,
    /// The `is_rest_of_ctx` inputs captured before the pass borrows the prompt (Python reads them
    /// live inside the loop; the in-flight pass holds the prompt, so they are snapshotted per pass).
    pub(super) rest_ids_clip: bool,
    pub(super) rest_prompt_n: Option<i64>,
    // per-pass flags (owned)
    pub(super) wrap: bool,
    pub(super) looped: bool,
    pub(super) loop_reason: String,
    pub(super) reopened: bool,
    pub(super) asked: bool,
    pub(super) drained: bool,
    pub(super) resumed: bool,
    pub(super) ended_thinking: bool,
    pub(super) opens: bool,
    pub(super) over: bool,
    pub(super) broke: bool,
    pub(super) disconnected: bool,
    /// The answer lead a reopened-then-closed thinking forces (Python's `forced_answer_lead`).
    pub(super) forced_answer_lead: Option<String>,
    // per-pass constants (copies)
    pub(super) one_call: bool,
    pub(super) phase_thinking: bool,
    pub(super) may_think: bool,
    pub(super) thinking: bool,
    // per-request reply objects (references)
    pub(super) parser: &'a mut Box<dyn Parser>,
    pub(super) detok: &'a mut Detokenizer<T>,
    pub(super) hold: &'a mut ToolMarkupHold,
    pub(super) stops: &'a mut Option<StopMatcher>,
    pub(super) lp_channels: &'a mut Option<Channels>,
    pub(super) watch: &'a mut ThinkWatch,
    pub(super) tail: &'a mut String,
    pub(super) raw_ids: &'a mut Vec<u32>,
    // per-request mutable locals (references)
    pub(super) seg: &'a mut Vec<u32>,
    pub(super) thought: &'a mut i64,
    pub(super) thinking_n: &'a mut i64,
    pub(super) max_new: &'a mut i64,
    pub(super) cap: &'a mut i64,
    pub(super) budget: &'a mut Option<i64>,
    pub(super) budget_ready: &'a mut bool,
    pub(super) force: &'a mut Option<String>,
    pub(super) reopen_force: &'a mut Option<String>,
    pub(super) left_thinking: &'a mut bool,
    pub(super) was_thinking: &'a mut bool,
    pub(super) thinking_closed: &'a mut bool,
    pub(super) reopen_closes: &'a mut u32,
    pub(super) quoted: &'a mut bool,
    pub(super) quoted_n: &'a mut u32,
    pub(super) marker: &'a mut String,
    pub(super) answered: &'a mut bool,
    pub(super) pt_settled: &'a mut bool,
    pub(super) finish: &'a mut String,
    pub(super) closed_early: &'a mut bool,
    // per-request shared (references)
    pub(super) tools: Option<&'a [Value]>,
    pub(super) live: Option<&'a LiveRequest>,
}

pub(super) enum CoreAccess<'a, T: ControlSource + DetokSource + CoreTokenizer> {
    Direct(&'a mut ServiceCore<T>),
    Shared(&'a Arc<Mutex<ServiceCore<T>>>),
}

impl<T: ControlSource + DetokSource + CoreTokenizer> CoreAccess<'_, T> {
    pub(super) fn with<R>(&mut self, f: impl FnOnce(&mut ServiceCore<T>) -> R) -> R {
        match self {
            CoreAccess::Direct(core) => f(core),
            CoreAccess::Shared(arc) => {
                let mut guard = arc.lock().unwrap();
                f(&mut guard)
            }
        }
    }

    pub(super) fn ensure_loaded(&mut self) -> Result<(), ServerFailure> {
        match self {
            CoreAccess::Direct(core) => core.ensure_loaded(),
            CoreAccess::Shared(arc) => crate::service_load::ensure_loaded_shared(arc),
        }
    }
}

pub(super) struct StepEnv<'a, T: ControlSource + DetokSource + CoreTokenizer> {
    pub(super) tok: &'a T,
    pub(super) dialect: &'a Arc<dyn Dialect + Send + Sync>,
    pub(super) stop_ids: &'a HashSet<u32>,
    pub(super) status_lock: &'a Arc<Mutex<()>>,
    pub(super) thinking_max_codeblocks: usize,
    pub(super) thinking_loop_tokens: i64,
    pub(super) wrap_up_cost: i64,
}

/// Python's `for t in gen:` body for one generated token (service.py:293–437): the stop-token
/// handlings, detokenise + parse + cut, the logprob entry, the reuse/progress bookkeeping, the
/// keep-alive ping, and the stop-string / thinking-loop / reopen / answer-now / force state machines.
/// Returns [`SoloFlow::Stop`] for Python's `break` (with `pl.broke` set) or a consumer disconnect
/// (with `pl.disconnected` set); [`SoloFlow::Continue`] otherwise.
#[allow(clippy::too_many_arguments)]
pub(super) fn token_step<T>(
    env: &StepEnv<'_, T>,
    engine: &Arc<dyn EngineFacts>,
    st: &Arc<Mutex<RequestStatus>>,
    rate: &Arc<Mutex<VecDeque<(f64, i64)>>>,
    soft: Option<&Arc<WakeEvent>>,
    pl: &mut PassLoop<'_, T>,
    on_progress: &mut dyn FnMut(f64, &Arc<Mutex<RequestStatus>>) -> f64,
    emit: &mut dyn FnMut(ServiceItem) -> ServiceFlow,
    pick: PickToken,
) -> SoloFlow
where
    T: ControlSource + DetokSource + CoreTokenizer,
{
    let t = pick.id as u32;
    pl.n += 1;

    // ── The engine's end token (service.py:294–320) ──────────────────────────────────────
    if env.stop_ids.contains(&t) {
        let state = pl.parser.state();
        // It closes a thinking block at a clean point: the turn ended inside the thinking.
        if state == "reasoning" && !*pl.closed_early && pl.parser.buf().is_empty() && !pl.detok.pending()
        {
            pl.n -= 1;
            pl.ended_thinking = true;
            pl.broke = true;
            return SoloFlow::Stop;
        }
        // It ends a forced call's opening at a clean point: write the call.
        let forced = pl.force.as_deref().is_some_and(|f| !f.is_empty());
        let opens_at = (env.dialect.thinks_in_blocks()
            && pl.parser.buf().is_empty()
            && (state == "between" || state == "content"))
            || (env.dialect.closes_message_for_call()
                && ((state == "content" && pl.parser.buf().is_empty()) || state == "header"));
        if forced && !pl.detok.pending() && opens_at {
            pl.n -= 1;
            pl.opens = true;
            pl.broke = true;
            return SoloFlow::Stop;
        }
        // It is a quoted marker the answer ended on: the reply goes on with it as text.
        if state == "content"
            && *pl.quoted_n < QUOTE_CONTINUE_MAX as u32
            && !pl.detok.pending()
            && pl.parser.buf().trim_matches('\n').is_empty()
            && pl.parser.ends_in_quote()
        {
            pl.n -= 1;
            *pl.quoted = true;
            *pl.marker = env.tok.decode_all(&[t]);
            *pl.quoted_n += 1;
            pl.broke = true;
            return SoloFlow::Stop;
        }
        // A plain end token: the reply stopped on its own.
        *pl.finish = "stop".to_string();
        pl.raw_ids.push(t);
        pl.broke = true;
        return SoloFlow::Stop;
    }

    // ── Decode, parse, cut (service.py:321–330) ──────────────────────────────────────────
    pl.raw_ids.push(t);
    pl.seg.push(t);
    let reasoning = pl.parser.state() == "reasoning";
    pl.watch.token(t, reasoning);
    if reasoning {
        *pl.thinking_n += 1;
    }
    let piece = pl.detok.push(t);
    if !piece.is_empty() {
        // `tail = (tail + piece)[-2:]` — keep at most the last 2 characters in place.
        let p_chars = piece.chars().count();
        if p_chars >= 2 {
            pl.tail.clear();
            let start = piece
                .char_indices()
                .nth(p_chars - 2)
                .map_or(0, |(b, _)| b);
            pl.tail.push_str(&piece[start..]);
        } else {
            pl.tail.push_str(&piece);
            let total = pl.tail.chars().count();
            if total > 2 {
                let drop_bytes = pl
                    .tail
                    .char_indices()
                    .nth(total - 2)
                    .map_or(0, |(b, _)| b);
                pl.tail.drain(..drop_bytes);
            }
        }
    }
    let state0 = pl.parser.state();
    let fed = pl.parser.feed(&piece);
    let evs = cut_events(pl.stops.as_mut(), &mut *pl.hold, fed);
    if !*pl.answered
        && evs
            .iter()
            .any(|ev| matches!(ev.kind, EventKind::Content | EventKind::ToolStart | EventKind::ToolCall))
    {
        *pl.answered = true;
    }
    // The state machines below read these events; Python iterates the list without consuming it, but
    // the emit loop moves `evs`, so their verdicts are computed here first.
    let evs_tool_or_answer = evs.iter().any(
        |ev| {
            matches!(ev.kind, EventKind::ToolStart | EventKind::ToolCall)
                || (ev.kind == EventKind::Content && !ev.text.trim().is_empty())
        },
    );
    let evs_has_tool_call = evs.iter().any(|ev| ev.kind == EventKind::ToolCall);
    let evs_has_tool = evs.iter().any(|ev| matches!(ev.kind, EventKind::ToolStart | EventKind::ToolCall));

    // ── Logprobs (service.py:331–340) ────────────────────────────────────────────────────
    if let Some(ch) = pl.lp_channels.as_mut() {
        let entry = if pick.lp.is_some() {
            let tok_ref = env.tok;
            let bytes_of = |id: i64| -> Vec<u8> {
                let uid = id as u32;
                tok_ref
                    .token_bytes_at(uid)
                    .map(|b| b.to_vec())
                    .unwrap_or_else(|| tok_ref.decode_all(&[uid]).into_bytes())
            };
            Some(logprobs::entry(&bytes_of, &pick))
        } else {
            None
        };
        // Trailing chars a finished call left buffered belong to the next channel, not this one.
        let held = pl.hold.text().chars().count()
            + if state0 == "call"
                && pl.parser.state() == "content"
                && evs.iter().any(|ev| ev.kind == EventKind::ToolCall)
            {
                pl.parser.buf().chars().count()
            } else {
                0
            };
        let items = ch.token(entry, state0, pl.parser.state(), &evs, held);
        for item in items {
            if emit(ServiceItem::Logprobs(item.0, item.1, item.2)) == ServiceFlow::Stop {
                pl.disconnected = true;
                return SoloFlow::Stop;
            }
        }
    }
    note_progress(env.status_lock, &**engine, pl.n, &evs, st, rate);

    // ── The prefix reuse, once the engine reports it (service.py:342–347) ────────────────
    if !pl.reused_recorded {
        let mut guard = st.lock().unwrap();
        if guard.reused.is_some() {
            pl.reused_recorded = true;
        } else if let Some(rl) = engine.last() {
            if rl.last_gen != pl.engine_last0_gen && rl.last.reused.is_some() {
                let reused = rl.last.reused.unwrap().min(pl.len_ids);
                guard.reused = Some(reused);
                pl.reused_recorded = true;
            }
        }
    }
    pl.last_print = on_progress(pl.last_print, st);

    // ── Emit the events (service.py:349–355) ─────────────────────────────────────────────
    let had_events = !evs.is_empty();
    for ev in evs {
        if emit(ServiceItem::Event(ev)) == ServiceFlow::Stop {
            pl.disconnected = true;
            return SoloFlow::Stop;
        }
    }
    let now_mono = crate::engine_control::monotonic_secs();
    if had_events {
        pl.last_out = now_mono;
    } else if now_mono - pl.last_out >= KEEPALIVE_S {
        pl.last_out = now_mono;
        if emit(ServiceItem::Ping) == ServiceFlow::Stop {
            pl.disconnected = true;
            return SoloFlow::Stop;
        }
    }

    // ── A stop string ended the answer (service.py:356–358) ──────────────────────────────
    if pl.stops.as_ref().is_some_and(|s| s.hit().is_some()) {
        *pl.finish = "stop".to_string();
        pl.broke = true;
        return SoloFlow::Stop;
    }

    // ── The thinking looped or stagnated (service.py:359–366) ────────────────────────────
    let think_stagnated = pl
        .watch
        .stagnated(&piece, pl.parser.state() == "reasoning", env.thinking_max_codeblocks);
    let looped = (env.thinking_loop_tokens != 0 && pl.watch.run_n() as i64 >= env.thinking_loop_tokens)
        || !think_stagnated.is_empty();
    if looped
        && pl.parser.state() == "reasoning"
        && pl.parser.buf().is_empty()
        && !pl.detok.pending()
    {
        pl.wrap = true;
        pl.looped = true;
        pl.loop_reason = if !think_stagnated.is_empty() {
            think_stagnated
        } else {
            format!("repeated one token {} times", pl.watch.run_n())
        };
        pl.watch.reset_fences();
        pl.broke = true;
        return SoloFlow::Stop;
    }

    // ── A forced call the model may or may not make on its own (service.py:367–378) ──────
    if pl.reopen_force.is_some() {
        if evs_tool_or_answer {
            *pl.reopen_force = None; // the model answered or called on its own: leave it
        } else if pl.parser.state() != "reasoning" {
            // a block that thought, then closed with no answer or call after it
            *pl.left_thinking = *pl.left_thinking || *pl.was_thinking;
        } else if *pl.left_thinking && pl.parser.buf().is_empty() && !pl.detok.pending() {
            // a second thinking block with nothing said: close it and write the call
            *pl.force = pl.reopen_force.clone();
            *pl.reopen_force = None;
            pl.wrap = true;
            pl.reopened = true;
            pl.broke = true;
            return SoloFlow::Stop;
        } else {
            *pl.was_thinking = true;
        }
    }

    // ── The thinking reopened after an answer or call (service.py:379–386) ───────────────
    if *pl.thinking_closed
        && *pl.reopen_closes < 2
        && pl.parser.state() == "reasoning"
        && pl.parser.buf().is_empty()
        && !pl.detok.pending()
        && env.dialect.answer_lead_for(None) != env.dialect.answer_lead_for(pl.tools)
    {
        pl.wrap = true;
        pl.looped = true;
        pl.loop_reason = "reopened after closing".to_string();
        pl.forced_answer_lead = Some(env.dialect.answer_lead_for(None));
        *pl.reopen_closes += 1;
        pl.broke = true;
        return SoloFlow::Stop;
    }

    // ── No second call after a forced one (service.py:387–389) ───────────────────────────
    if pl.one_call && evs_has_tool_call {
        *pl.finish = "stop".to_string();
        pl.broke = true;
        return SoloFlow::Stop;
    }

    // ── The thinking phase stopped: let the next pass answer (service.py:390–398) ────────
    if pl.phase_thinking
        && !pl.phase_stopped
        && pl.parser.state() != "reasoning"
        && !(UNOPENED.contains(&pl.parser.state()) && *pl.thinking_n == 0 && !*pl.answered)
        && pl.parser.buf().is_empty()
        && !pl.detok.pending()
    {
        if let Some(s) = soft {
            s.set(); // the tag closed the thinking: the next pass answers
            pl.phase_stopped = true;
        } else if pl.n < *pl.max_new && !force_set(pl.force) {
            pl.resumed = true; // no soft stop: end this pass at the phase boundary
            pl.broke = true;
            return SoloFlow::Stop;
        }
    }

    // ── The thinking budget ran out (service.py:399–418) ─────────────────────────────────
    let budget_now = *pl.budget;
    if budget_now.is_some_and(|b| b != 0) && pl.parser.state() == "reasoning" {
        let budget = budget_now.unwrap();
        *pl.thought += 1;
        let capped = pl.capped;
        if *pl.thought >= budget
            && !pl.over
            && pl.parser.buf().is_empty()
            && !pl.detok.pending()
            && !(capped && pl.n - pl.n_pass0 >= *pl.cap)
        {
            // The live room a wrap-up would need; the engine's own cap and a missing soft stop
            // both mean the wrap-up does not fit, so close the thinking here instead.
            let run_last = engine.last();
            let fresh_last = run_last
                .filter(|rl| rl.last_gen != pl.pass_last0_gen)
                .map(|rl| rl.last.clone());
            let pp: ProgressState = engine.prompt_progress().unwrap_or_default();
            let ctx_now = (engine.max_context() as i64).max(engine.known_ctx() as i64);
            let rest_of_ctx =
                is_rest_of_ctx(pl.rest_ids_clip, pl.rest_prompt_n, engine, *pl.max_new, pl.n_pass0);
            let (_, live_room, _) = pass_effective(
                fresh_last.as_ref(),
                &pp,
                ctx_now,
                *pl.cap,
                *pl.max_new,
                pl.n,
                pl.seg.len() as i64,
                rest_of_ctx,
                false,
                true,
            );
            if capped || soft.is_none() || live_room - env.wrap_up_cost < 2 * WRAP_SOFT_MAX {
                pl.wrap = true;
                pl.broke = true;
                return SoloFlow::Stop;
            }
            // the pass goes on past the budget: the engine stops at its own pace and the tokens it
            // still writes are kept, so the next pass extends what it holds
            if let Some(s) = soft {
                s.set();
            }
            pl.over = true;
        } else if pl.over
            && *pl.thought >= budget + WRAP_SOFT_MAX
            && pl.parser.buf().is_empty()
            && !pl.detok.pending()
        {
            // the engine did not stop soon enough: the answer keeps its room
            pl.wrap = true;
            pl.broke = true;
            return SoloFlow::Stop;
        }
    }

    // ── The live request's state (service.py:419–428) ────────────────────────────────────
    if let Some(live) = pl.live {
        let state = pl.parser.state();
        let thinking_state =
            state == "reasoning" || (pl.thinking && UNOPENED.contains(&state) && !*pl.answered);
        live.set_state(if thinking_state {
            LiveState::Thinking
        } else {
            LiveState::Answering
        });
        if live.answer_now_is_set() && state == "reasoning" {
            if let Some(s) = soft {
                s.set(); // the close follows the engine's last token
            } else if pl.parser.buf().is_empty() && !pl.detok.pending() {
                pl.wrap = true;
                pl.asked = true;
                pl.broke = true;
                return SoloFlow::Stop;
            }
        }
    }

    // ── A forced call the model has not made yet (service.py:429–437) ────────────────────
    if force_set(pl.force) {
        if evs_has_tool {
            *pl.force = None; // the model is writing a call of its own
        } else if (pl.parser.state() == "content"
            || (env.dialect.thinks_in_blocks()
                && state0 == "reasoning"
                && pl.parser.state() == "between"))
            && pl.parser.buf().is_empty()
            && !pl.detok.pending()
        {
            pl.opens = true; // at a clean point right after the thinking
            pl.broke = true;
            return SoloFlow::Stop;
        }
    }

    SoloFlow::Continue
}

