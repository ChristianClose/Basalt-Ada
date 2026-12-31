#[allow(unused_imports)]
use super::*;

#[allow(unused_variables, unused_mut)]
pub(super) fn retry_or_continue<'a, T: ControlSource + DetokSource + CoreTokenizer>(
    access: &mut CoreAccess<'_, T>,
    state: ChatState<'a, T>,
    res: PassResult,
    emit: &mut dyn FnMut(ServiceItem) -> ServiceFlow,
) -> (ChatState<'a, T>, bool) {
    let ChatState {
        mut ids, tools_ref, declared, mut max_new, thinking, stream_tools, pin_session,
        session, cancel, live, mut force, mut sampling, dialect, tok, stop_ids, status_lock,
        thinking_max_codeblocks, thinking_loop_tokens, wrap_up_cost, answer_room, stopping,
        engine, st, rate, par, path, arrived, emb, engine_last0, before, mut stamps,
        mut kv_refused, mut parser, mut hold, mut markup_retried, mut parser_done, mut deferred_evs,
        mut detok, mut n, mut finish, mut lp_channels, mut thinking_n, mut wrap_up, mut answered,
        mut stops, has_grammar, one_call, mut left_thinking, mut was_thinking, mut tail,
        mut reused0, mut prompt_ms0, mut raw_ids, mut body_err, mut disconnected, mut last_print,
        mut cont_prompt, mut thought, mut budget, mut budget_ready, mut reopen_force,
        mut closed_early, mut thinking_closed, mut reopen_closes, mut quoted, mut quoted_n,
        mut marker, mut pt_settled, mut watch, mut reply_at, mut pass_hit_cap, mut room_exhausted,
        mut gprompt0, soft_stops,
    } = state;
    let PassResult {
        wrap, opens, ended_thinking, resumed, looped, asked, reopened, over,
        loop_reason, forced_answer_lead, rest_of_ctx, n_pass0, room_left, seg,
        parser_state, soft_set: _,
    } = res;
    let should_continue = 'retry: {
            if hold.armed
                && !cancel.is_set()
                && !(wrap || opens || ended_thinking || resumed || quoted)
                && parser_state == "content"
                && stops.as_ref().map(|s| s.hit().is_none()).unwrap_or(true)
            {
                let deferred = cut_events(stops.as_mut(), &mut hold, parser.finish(false));
                parser_done = true;
                deferred_evs = deferred.clone();
                let dead = if !hold.held.is_empty() && !hold.calls {
                    dead_markup_tail(&hold.text())
                } else {
                    None
                };
                let mut retried = false;
                if let Some(dead) = dead {
                    let names: Vec<String> = markup_names(&hold.text())
                        .into_iter()
                        .filter(|x| !declared.contains(x))
                        .collect();
                    let kind = if !names.is_empty() { "rejected" } else { dead.1 };
                    let note = tool_retry_note(
                        kind,
                        &names.iter().take(3).cloned().collect::<Vec<_>>(),
                        &declared,
                    );
                    let extra_text = format!(
                        "{IM_END}\n<|im_start|>user\n{note}{IM_END}\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                    );
                    let extra = tok.encode(&extra_text, true, &[], &[]);
                    if room_left - extra.len() as i64 >= TOOL_RETRY_MIN_ROOM as i64 {
                        let mut retry_evs = deferred.clone();
                        retry_evs.extend(hold.split(dead.0));
                        let dropped = hold.drop();
                        if let Some(ch) = lp_channels.as_mut() {
                            if !retry_evs.is_empty() {
                                ch.drop_tail(dropped.len());
                                let items = ch.finish(&retry_evs, false);
                                for item in items {
                                    if emit(ServiceItem::Logprobs(item.0, item.1, item.2))
                                        == ServiceFlow::Stop
                                    {
                                        disconnected = true;
                                        break;
                                    }
                                }
                            }
                            ch.clear_pending();
                            ch.clear_frame();
                        }
                        for ev in retry_evs {
                            if emit(ServiceItem::Event(ev)) == ServiceFlow::Stop {
                                disconnected = true;
                                break;
                            }
                        }
                        deferred_evs = Vec::new();
                        hold.armed = false;
                        markup_retried = Some(json!({
                            "reason": kind,
                            "chars": dropped.len(),
                            "names": names.iter().take(3).cloned().collect::<Vec<_>>(),
                        }));
                        println!(
                            "[server] the reply ended in tool-call markup that is no call ({kind}{}; {} characters held back): writing the reply's end again once",
                            if names.is_empty() { String::new() } else { format!(": {}", names.iter().take(3).cloned().collect::<Vec<_>>().join(", ")) },
                            dropped.len()
                        );
                        let eos_dropped = ((n - n_pass0) - seg.len() as i64).max(0);
                        max_new -= extra.len() as i64 - if rest_of_ctx { eos_dropped } else { 0 };
                        let base_ids = current_prompt_ids(&mut ids, cont_prompt.as_ref());
                        let base_len_retry = base_ids.len();
                        let mut new_ids = base_ids;
                        new_ids.extend_from_slice(&seg);
                        new_ids.extend_from_slice(&extra);
                        cont_prompt = Some(new_ids);
                        reply_at = Some(base_len_retry as i64);
                        parser = dialect.parser(false, tools_ref, stream_tools);
                        let marks = match access.with(|core| core.marks()) {
                            Ok(marks) => marks,
                            Err(e) => {
                                body_err = Some(setup_failure(e));
                                break 'retry false;
                            }
                        };
                        detok = Detokenizer::new(tok.clone(), marks);
                        tail = String::new();
                        closed_early = true;
                        force = None;
                        budget = None;
                        parser_done = false;
                        finish = "length".to_string();
                        retried = true;
                    }
                }
                if disconnected {
                    break 'retry false;
                }
                if retried {
                    break 'retry true;
                }
            }

            if !(wrap || opens || ended_thinking || resumed || quoted) || cancel.is_set() {
                break 'retry false;
            }

            let forced_here = force_set(&force) && (ended_thinking || wrap);
            if ended_thinking {
                closed_early = true;
                thinking_closed = true;
            } else if wrap {
                budget = None;
                thinking_closed = true;
            }
            let lead = forced_answer_lead.unwrap_or_else(|| dialect.answer_lead_for(tools_ref));
            let cont = access.with(|core| {
                core.continuation(ContinuationArgs {
                    ended_thinking,
                    wrap,
                    resumed,
                    quoted,
                    force: force.clone(),
                    room_left,
                    parser: parser.as_ref(),
                    tail: &tail,
                    n,
                    thought,
                    thinking_n,
                    looped,
                    asked,
                    reopened,
                    loop_reason: if loop_reason.is_empty() {
                        None
                    } else {
                        Some(loop_reason)
                    },
                    run_n: watch.run_n() as i64,
                    marker: &marker,
                    answer_lead: Some(lead.as_str()),
                })
            });
            if cont.stop.as_deref() == Some("stop") {
                finish = "stop".to_string();
                break 'retry false;
            }
            if cont.stop.as_deref() == Some("room") {
                room_exhausted = true;
                break 'retry false;
            }
            if wrap && !(ended_thinking || asked || reopened) {
                let why = if looped { "loop" } else { "budget" };
                wrap_up = Some(why.to_string());
            }
            let extra = cont.extra.clone();
            let close_n = cont.close_n;
            force = cont.force.clone();
            for t in &extra {
                n += 1;
                raw_ids.push(*t);
                if parser.state() == "reasoning" {
                    thinking_n += 1;
                }
                let state0 = parser.state();
                let piece = detok.push(*t);
                let evs = cut_events(stops.as_mut(), &mut hold, parser.feed(&piece));
                if !answered
                    && evs.iter().any(|ev| {
                        matches!(ev.kind, EventKind::Content | EventKind::ToolStart | EventKind::ToolCall)
                    })
                {
                    answered = true;
                }
                if let Some(ch) = lp_channels.as_mut() {
                    let items = ch.token(None, state0, parser.state(), &evs, hold.text().chars().count());
                    for item in items {
                        if emit(ServiceItem::Logprobs(item.0, item.1, item.2)) == ServiceFlow::Stop {
                            disconnected = true;
                            break;
                        }
                    }
                }
                note_progress(&status_lock, &*engine, n, &evs, &st, &rate);
                for ev in evs {
                    if emit(ServiceItem::Event(ev)) == ServiceFlow::Stop {
                        disconnected = true;
                        break;
                    }
                }
                if disconnected {
                    break;
                }
            }
            if ended_thinking || wrap {
                let banned = access.with(|core| {
                    core.ban_reasoning(
                        if sampling.is_null() { None } else { sampling.as_object() },
                    )
                });
                if let Some(banned) = banned {
                    sampling = Value::Object(banned);
                }
            }
            if let Some(l) = &live {
                let state = if parser.state() == "reasoning"
                    || (thinking && UNOPENED.contains(&parser.state()) && !answered)
                {
                    LiveState::Thinking
                } else {
                    LiveState::Answering
                };
                l.set_state(state);
            }
            if stops.as_ref().map(|s| s.hit().is_some()).unwrap_or(false) {
                finish = "stop".to_string();
                break 'retry false;
            }

            let base_ids = current_prompt_ids(&mut ids, cont_prompt.as_ref());
            let base_len = base_ids.len() as i64;
            let mut new_ids = base_ids;
            new_ids.extend_from_slice(&seg);
            new_ids.extend_from_slice(&extra);
            let new_len = new_ids.len() as i64;
            cont_prompt = Some(new_ids);
            reply_at = Some(if reply_at.is_none() { base_len } else { reply_at.unwrap() });
            {
                let mut map = sampling.as_object().cloned().unwrap_or_default();
                map.insert(REPLY_KEY.to_string(), json!(reply_at.unwrap()));
                sampling = Value::Object(map);
            }
            if has_grammar {
                if resumed || quoted {
                    if gprompt0.is_none() {
                        gprompt0 = Some(base_len);
                    }
                } else if opens || forced_here {
                    gprompt0 = Some(base_len + seg.len() as i64 + close_n as i64);
                    if dialect.closes_message_for_call()
                        && sampling.get(GRAMMAR_KEY).is_some_and(Value::is_object)
                    {
                        let mut grammar = sampling.get(GRAMMAR_KEY).cloned().unwrap_or_default();
                        if let Value::Object(ref mut g) = grammar {
                            g.insert("think".to_string(), json!(false));
                        }
                        let mut map = sampling.as_object().cloned().unwrap_or_default();
                        map.insert(GRAMMAR_KEY.to_string(), grammar);
                        sampling = Value::Object(map);
                    }
                } else {
                    gprompt0 = None;
                }
                if let Some(g) = gprompt0 {
                    if g > 0 && (g as i64) < new_len {
                        let mut map = sampling.as_object().cloned().unwrap_or_default();
                        map.insert(GPROMPT_KEY.to_string(), json!(g));
                        sampling = Value::Object(map);
                    } else if let Some(map) = sampling.as_object() {
                        if map.contains_key(GPROMPT_KEY) {
                            let mut new_map = map.clone();
                            new_map.remove(GPROMPT_KEY);
                            sampling = Value::Object(new_map);
                        }
                    }
                }
            }
            quoted = false;
        true
    };
    (ChatState {
        ids, tools_ref, declared, max_new, thinking, stream_tools, pin_session,
        session, cancel, live, force, sampling, dialect, tok, stop_ids, status_lock,
        thinking_max_codeblocks, thinking_loop_tokens, wrap_up_cost, answer_room, stopping,
        engine, st, rate, par, path, arrived, emb, engine_last0, before, stamps,
        kv_refused, parser, hold, markup_retried, parser_done, deferred_evs,
        detok, n, finish, lp_channels, thinking_n, wrap_up, answered,
        stops, has_grammar, one_call, left_thinking, was_thinking, tail,
        reused0, prompt_ms0, raw_ids, body_err, disconnected, last_print,
        cont_prompt, thought, budget, budget_ready, reopen_force,
        closed_early, thinking_closed, reopen_closes, quoted, quoted_n,
        marker, pt_settled, watch, reply_at, pass_hit_cap, room_exhausted,
        gprompt0, soft_stops,
    }, should_continue)
}

#[allow(unused_variables, unused_mut)]
pub(super) fn settle_and_emit_tail<'a, T: ControlSource + DetokSource + CoreTokenizer>(
    access: &mut CoreAccess<'_, T>,
    state: ChatState<'a, T>,
    wait_key: WaitKey,
    turn: Option<Option<crate::service_turn::FifoGuard>>,
    emit: &mut dyn FnMut(ServiceItem) -> ServiceFlow,
) -> Result<(), SoloFailure> {
    let ChatState {
        mut ids, tools_ref, declared, mut max_new, thinking, stream_tools, pin_session,
        session, cancel, live, mut force, mut sampling, dialect, tok, stop_ids, status_lock,
        thinking_max_codeblocks, thinking_loop_tokens, wrap_up_cost, answer_room, stopping,
        engine, st, rate, par, path, arrived, emb, engine_last0, before, mut stamps,
        mut kv_refused, mut parser, mut hold, mut markup_retried, mut parser_done, mut deferred_evs,
        mut detok, mut n, mut finish, mut lp_channels, mut thinking_n, mut wrap_up, mut answered,
        mut stops, has_grammar, one_call, mut left_thinking, mut was_thinking, mut tail,
        mut reused0, mut prompt_ms0, mut raw_ids, mut body_err, mut disconnected, mut last_print,
        mut cont_prompt, mut thought, mut budget, mut budget_ready, mut reopen_force,
        mut closed_early, mut thinking_closed, mut reopen_closes, mut quoted, mut quoted_n,
        mut marker, mut pt_settled, mut watch, mut reply_at, mut pass_hit_cap, mut room_exhausted,
        mut gprompt0, soft_stops,
    } = state;
    let path_ref: &str = path.as_deref().unwrap_or("");
    let mut timings: Option<crate::service_core::Timings> = None;
    if !disconnected && body_err.is_none() {
        if cancel.is_set() {
            finish = "cancel".to_string();
        } else if finish == "length"
            && !(pass_hit_cap || room_exhausted)
            && stopping.load(std::sync::atomic::Ordering::Relaxed)
        {
            finish = "error".to_string();
            body_err = Some(SoloFailure::Died("the server is stopping".to_string()));
        }

        if let Some(l) = &live {
            l.set_state(LiveState::Finished);
        }
        let prompt_tokens_settle = cont_prompt
            .as_ref()
            .map(|v| v.len() as i64)
            .unwrap_or_else(|| ids.len());
        timings = access.with(|core| {
            core.settle_request_n(
                &st,
                par,
                path_ref,
                prompt_tokens_settle,
                n,
                &finish,
                cancel.is_set(),
                before.map(|b| b.last_gen),
                reused0,
                prompt_ms0,
                arrived,
                stamps.get("admitted").copied(),
                kv_refused,
                finish == "length" && parser.state() == "reasoning",
                if crate::service_core::DEBUG.load(std::sync::atomic::Ordering::Relaxed) {
                    Some(raw_ids.as_slice())
                } else {
                    None
                },
            )
        });
    }

    // Phase 5: outer cleanup + tail emit without core's mutex.
    if let Some(emb_path) = &emb {
        let _ = std::fs::remove_file(emb_path);
    }
    access.with(|core| {
        core.waiting.remove(&wait_key.id());
    });
    drop(turn);

    if disconnected {
        return Ok(());
    }
    if let Some(e) = body_err {
        return Err(e);
    }

    let in_call = !parser_done && parser.state() == "call";
    let mut last_evs: Vec<Event> = if parser_done {
        std::mem::take(&mut deferred_evs)
    } else if finish == "length" && (parser_is_output(&*parser) || dialect.capped_finish()) {
        cut_events(stops.as_mut(), &mut hold, parser.finish(true))
    } else {
        cut_events(stops.as_mut(), &mut hold, parser.finish(false))
    };
    last_evs.extend(hold.release());

    if stops.as_ref().map(|s| s.hit().is_some()).unwrap_or(false) && finish == "length" {
        finish = "stop".to_string();
    }
    if let Some(ch) = lp_channels.as_mut() {
        if stops.as_ref().map(|s| s.hit().is_some()).unwrap_or(false) {
            ch.clear_pending();
        }
        let items = ch.finish(&last_evs, in_call);
        for item in items {
            if emit(ServiceItem::Logprobs(item.0, item.1, item.2)) == ServiceFlow::Stop {
                return Ok(());
            }
        }
    }
    for ev in last_evs {
        if emit(ServiceItem::Event(ev)) == ServiceFlow::Stop {
            return Ok(());
        }
    }
    if let Some(s) = stops.as_ref() {
        if s.hit().is_none() && !s.held().is_empty() {
            let flushed = {
                let s = stops.as_mut().unwrap();
                s.flush()
            };
            if emit(ServiceItem::Event(Event::content(flushed))) == ServiceFlow::Stop {
                return Ok(());
            }
        }
    }

    let prompt_tokens = ids.len() as u64;
    let reused = timings.as_ref().map(|t| t.cache_n).unwrap_or(0) as u64;
    let mut done = DoneFacts {
        finish: finish.clone(),
        completion_tokens: n as u64,
        reasoning_tokens: thinking_n as u64,
        reused: Some(reused),
        prompt_tokens,
        timings: timings.as_ref().map(timings_value),
        stop_sequence: stops.as_ref().and_then(|s| s.hit()).map(str::to_string),
        reasoning_wrap_up: wrap_up.clone().map(Value::String),
        tool_markup_retry: markup_retried.clone(),
        unread_tool_markup: None,
    };
    if hold.armed && !declared.is_empty() {
        let reply_text = hold.reply_text();
        if let Some(tail_markup) = dead_markup_tail(&reply_text) {
            let names: Vec<String> = markup_names(&reply_text[tail_markup.0..])
                .into_iter()
                .take(3)
                .collect();
            done.unread_tool_markup = Some(json!({
                "reason": tail_markup.1,
                "chars": reply_text.chars().count() - tail_markup.0,
                "names": names,
            }));
        }
    }

    if emit(ServiceItem::Done(Box::new(done))) == ServiceFlow::Stop {
        return Ok(());
    }
    Ok(())
}
