#[allow(unused_imports)]
use super::*;

pub(super) struct ChatState<'a, T: ControlSource + DetokSource + CoreTokenizer> {
    pub(super) ids: ReqPrompt<'a>,
    pub(super) tools_ref: Option<&'a [Value]>,
    pub(super) declared: Vec<String>,
    pub(super) max_new: i64,
    pub(super) thinking: bool,
    pub(super) stream_tools: bool,
    pub(super) pin_session: bool,
    pub(super) session: Option<String>,
    pub(super) cancel: Arc<WakeEvent>,
    pub(super) live: Option<Arc<LiveRequest>>,
    pub(super) force: Option<String>,
    pub(super) sampling: Value,
    pub(super) dialect: Arc<dyn Dialect + Send + Sync>,
    pub(super) tok: T,
    pub(super) stop_ids: HashSet<u32>,
    pub(super) status_lock: Arc<Mutex<()>>,
    pub(super) thinking_max_codeblocks: usize,
    pub(super) thinking_loop_tokens: i64,
    pub(super) wrap_up_cost: i64,
    pub(super) answer_room: AnswerRoom,
    pub(super) stopping: Arc<AtomicBool>,
    pub(super) engine: Arc<dyn EngineFacts>,
    pub(super) st: Arc<Mutex<RequestStatus>>,
    pub(super) rate: Arc<Mutex<VecDeque<(f64, i64)>>>,
    pub(super) par: bool,
    pub(super) path: Option<String>,
    pub(super) arrived: f64,
    pub(super) emb: Option<String>,
    pub(super) engine_last0: Option<RunState>,
    pub(super) before: Option<RunState>,
    pub(super) stamps: HashMap<String, f64>,
    pub(super) kv_refused: Option<&'static str>,
    pub(super) parser: Box<dyn Parser>,
    pub(super) hold: ToolMarkupHold,
    pub(super) markup_retried: Option<Value>,
    pub(super) parser_done: bool,
    pub(super) deferred_evs: Vec<Event>,
    pub(super) detok: Detokenizer<T>,
    pub(super) n: i64,
    pub(super) finish: String,
    pub(super) lp_channels: Option<Channels>,
    pub(super) thinking_n: i64,
    pub(super) wrap_up: Option<String>,
    pub(super) answered: bool,
    pub(super) stops: Option<StopMatcher>,
    pub(super) has_grammar: bool,
    pub(super) one_call: bool,
    pub(super) left_thinking: bool,
    pub(super) was_thinking: bool,
    pub(super) tail: String,
    pub(super) reused0: Option<i64>,
    pub(super) prompt_ms0: Option<f64>,
    pub(super) raw_ids: Vec<u32>,
    pub(super) body_err: Option<SoloFailure>,
    pub(super) disconnected: bool,
    pub(super) last_print: f64,
    pub(super) cont_prompt: Option<Vec<u32>>,
    pub(super) thought: i64,
    pub(super) budget: Option<i64>,
    pub(super) budget_ready: bool,
    pub(super) reopen_force: Option<String>,
    pub(super) closed_early: bool,
    pub(super) thinking_closed: bool,
    pub(super) reopen_closes: u32,
    pub(super) quoted: bool,
    pub(super) quoted_n: u32,
    pub(super) marker: String,
    pub(super) pt_settled: bool,
    pub(super) watch: ThinkWatch,
    pub(super) reply_at: Option<i64>,
    pub(super) pass_hit_cap: bool,
    pub(super) room_exhausted: bool,
    pub(super) gprompt0: Option<i64>,
    pub(super) soft_stops: bool,
}

pub(super) struct PassResult {
    pub(super) wrap: bool,
    pub(super) opens: bool,
    pub(super) ended_thinking: bool,
    pub(super) resumed: bool,
    pub(super) looped: bool,
    pub(super) asked: bool,
    pub(super) reopened: bool,
    pub(super) over: bool,
    pub(super) loop_reason: String,
    pub(super) forced_answer_lead: Option<String>,
    pub(super) rest_of_ctx: bool,
    pub(super) n_pass0: i64,
    pub(super) room_left: i64,
    pub(super) seg: Vec<u32>,
    pub(super) parser_state: &'static str,
    pub(super) soft_set: bool,
}

#[allow(clippy::too_many_arguments, unused_variables, unused_mut)]
pub(super) fn run_one_pass<'a, T: ControlSource + DetokSource + CoreTokenizer>(
    access: &mut CoreAccess<'_, T>,
    state: ChatState<'a, T>,
    emit: &mut dyn FnMut(ServiceItem) -> ServiceFlow,
) -> (ChatState<'a, T>, Option<PassResult>) {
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
    let emb_ref: Option<&str> = emb.as_deref();
    let mut pass_res: Option<PassResult> = None;
    #[allow(clippy::never_loop)]
    'passes: loop {
            let soft: Option<Arc<WakeEvent>> = if soft_stops {
                Some(Arc::new(WakeEvent::new()))
            } else {
                None
            };

            let fixed = max_new > 1
                && !matches!(answer_room, AnswerRoomAlias::Auto)
                && answer_room_value(&answer_room).is_some_and(|r| r >= max_new - 1);
            let ids_clip_text = ids.is_text() && ids.as_text().map(|pt| pt.clip).unwrap_or(false);
            if thinking && !budget_ready && (fixed || !ids_clip_text) {
                let sampling_for_budget = if sampling.is_null() {
                    Value::Object(Map::new())
                } else {
                    sampling.clone()
                };
                match access.with(|core| core.answer_budget(&sampling_for_budget, max_new, budget)) {
                    Ok(b) => {
                        budget = b;
                        budget_ready = true;
                    }
                    Err(e) => {
                        body_err = Some(setup_failure(e));
                        break 'passes;
                    }
                }
            }
            let mut cap: i64 = max_new - n;
            let parser_state = parser.state();
            let may_think = parser_state == "reasoning"
                || (thinking && UNOPENED.contains(&parser_state) && thinking_n == 0 && !answered);
            let capped = budget.is_some() && may_think && budget.unwrap() - thought < cap;
            if capped {
                cap = (budget.unwrap() - thought).max(1);
            }

            let sampling_map: Option<Map<String, Value>> =
                if sampling.is_null() { None } else { sampling.as_object().cloned() };
            let (mut pass_sampling, phase_thinking) =
                phase_sampling(sampling_map.as_ref(), thinking, may_think);

            if ids.is_text() && ids_clip_text && cont_prompt.is_none() {
                let map = pass_sampling.get_or_insert_with(Map::new);
                map.insert(CLIP_KEY.to_string(), json!(true));
            }

            let pass_last0: Option<RunState> = engine.last();
            let n_pass0 = n;
            let mut seg: Vec<u32> = Vec::new();

            let (rest_ids_clip, rest_prompt_n) = rest_of_ctx_inputs(&ids, cont_prompt.as_ref());
            let cap_for_pass = cap;
            let mut pl = PassLoop {
                n,
                n_pass0,
                last_print,
                last_out: crate::engine_control::monotonic_secs(),
                len_ids: ids.len(),
                engine_last0_gen: engine_last0.as_ref().map(|r| r.last_gen).unwrap_or(u64::MAX),
                pass_last0_gen: pass_last0.as_ref().map(|r| r.last_gen).unwrap_or(u64::MAX),
                reused_recorded: false,
                phase_stopped: false,
                capped,
                rest_ids_clip,
                rest_prompt_n,
                wrap: false,
                looped: false,
                loop_reason: String::new(),
                reopened: false,
                asked: false,
                drained: false,
                resumed: false,
                ended_thinking: false,
                opens: false,
                over: false,
                broke: false,
                disconnected: false,
                forced_answer_lead: None,
                one_call,
                phase_thinking,
                may_think,
                thinking,
                parser: &mut parser,
                detok: &mut detok,
                hold: &mut hold,
                stops: &mut stops,
                lp_channels: &mut lp_channels,
                watch: &mut watch,
                tail: &mut tail,
                raw_ids: &mut raw_ids,
                seg: &mut seg,
                thought: &mut thought,
                thinking_n: &mut thinking_n,
                max_new: &mut max_new,
                cap: &mut cap,
                budget: &mut budget,
                budget_ready: &mut budget_ready,
                force: &mut force,
                reopen_force: &mut reopen_force,
                left_thinking: &mut left_thinking,
                was_thinking: &mut was_thinking,
                thinking_closed: &mut thinking_closed,
                reopen_closes: &mut reopen_closes,
                quoted: &mut quoted,
                quoted_n: &mut quoted_n,
                marker: &mut marker,
                answered: &mut answered,
                pt_settled: &mut pt_settled,
                finish: &mut finish,
                closed_early: &mut closed_early,
                tools: tools_ref,
                live: live.as_ref().map(|l| &**l),
            };

            let pass_prompt: PassPrompt = match &cont_prompt {
                Some(v) => PassPrompt::Ids(v),
                None => match &mut ids {
                    ReqPrompt::Text(pt) => PassPrompt::Text(pt),
                    ReqPrompt::Ids(v) => PassPrompt::Ids(v),
                },
            };
            let mut pass = EnginePass {
                prompt: pass_prompt,
                cap: cap_for_pass,
                sampling: pass_sampling.as_ref(),
                cancel: &cancel,
                stop_soon: soft.as_ref().map(|s| s),
                embeddings: emb_ref,
                session: session.as_deref(),
                stamps: Some(&mut stamps),
                pin_session,
            };

            let step_env = StepEnv {
                tok: &tok,
                dialect: &dialect,
                stop_ids: &stop_ids,
                status_lock: &status_lock,
                thinking_max_codeblocks,
                thinking_loop_tokens,
                wrap_up_cost,
            };

            let soft_for_closure = soft.clone();
            let gen_result = engine.generate(&mut pass, &mut |yield_: SoloYield| -> SoloFlow {
                match yield_ {
                    SoloYield::Heartbeat => {
                        if progress_due(pl.last_print, 1.0, &st) {
                            pl.last_print =
                                access.with(|core| core.progress(pl.last_print, 1.0, Some(&st)));
                        }
                        if emit(ServiceItem::Ping) == ServiceFlow::Stop {
                            pl.disconnected = true;
                            return SoloFlow::Stop;
                        }
                        SoloFlow::Continue
                    }
                    SoloYield::Token(tok_pick) => {
                        let mut on_progress = |lp: f64, s: &Arc<Mutex<RequestStatus>>| {
                            if progress_due(lp, 1.0, s) {
                                access.with(|core| core.progress(lp, 1.0, Some(s)))
                            } else {
                                lp
                            }
                        };
                        token_step(
                            &step_env,
                            &engine,
                            &st,
                            &rate,
                            soft_for_closure.as_ref(),
                            &mut pl,
                            &mut on_progress,
                            emit,
                            tok_pick,
                        )
                    }
                }
            });

            let _ = pass;

            let pl_n = pl.n;
            let pl_last_print = pl.last_print;
            let pl_thought = *pl.thought;
            let pl_thinking_n = *pl.thinking_n;
            let pl_max_new = *pl.max_new;
            let pl_cap = *pl.cap;
            let pl_budget = *pl.budget;
            let pl_budget_ready = *pl.budget_ready;
            let (
                wrap,
                looped,
                loop_reason,
                reopened,
                asked,
                resumed,
                ended_thinking,
                opens,
                over,
                broke,
                pl_disconnected,
                forced_answer_lead,
            ) = (
                pl.wrap,
                pl.looped,
                pl.loop_reason.clone(),
                pl.reopened,
                pl.asked,
                pl.resumed,
                pl.ended_thinking,
                pl.opens,
                pl.over,
                pl.broke,
                pl.disconnected,
                pl.forced_answer_lead.clone(),
            );
            let pl_drained = pl.drained;
            drop(pl);

            n = pl_n;
            last_print = pl_last_print;
            thought = pl_thought;
            thinking_n = pl_thinking_n;
            max_new = pl_max_new;
            cap = pl_cap;
            budget = pl_budget;
            budget_ready = pl_budget_ready;
            disconnected = pl_disconnected;
            let drained = pl_drained;

            let run_last: Option<RunState> = engine.last();
            access.with(|core| {
                core.count_pass(
                    &st,
                    run_last.as_ref(),
                    pass_last0.as_ref().map(|r| r.last_gen),
                    n - n_pass0,
                );
            });

            if disconnected {
                break 'passes;
            }

            if let Err(e) = gen_result {
                finish = "error".to_string();
                match e {
                    SoloFailure::Died(msg) => {
                        access.with(|core| core.say_died(&ServerFailure::EngineDied(msg.clone())));
                        body_err = Some(SoloFailure::Died(msg));
                    }
                    SoloFailure::Silent(msg) => {
                        access.with(|core| core.say_died(&ServerFailure::EngineSilent(msg.clone())));
                        body_err = Some(SoloFailure::Silent(msg));
                    }
                    SoloFailure::Request(req_err) => {
                        if let RequestError::KvRoom(_) = &req_err {
                            kv_refused = Some("admit");
                        }
                        println!("[server] error: engine reported {}", req_err.message());
                        body_err = Some(SoloFailure::Request(req_err));
                    }
                }
                break 'passes;
            }
            let drained = drained || (!broke && gen_result.is_ok());

            let (rest_ids_clip, rest_prompt_n) = rest_of_ctx_inputs(&ids, cont_prompt.as_ref());
            let rest_of_ctx = is_rest_of_ctx(rest_ids_clip, rest_prompt_n, &engine, max_new, n_pass0);
            let fresh_last = fresh_last_for(pass_last0.as_ref(), run_last.as_ref());
            let pp: ProgressState = engine.prompt_progress().unwrap_or_default();
            let ctx_now = (engine.max_context() as i64).max(engine.known_ctx() as i64);
            let (pass_cap, room_left, hit_cap) = pass_effective(
                fresh_last.as_ref(),
                &pp,
                ctx_now,
                cap,
                max_new,
                n,
                seg.len() as i64,
                rest_of_ctx,
                drained,
                live.is_some(),
            );
            if hit_cap {
                pass_hit_cap = true;
            }

            if let Some(rl) = run_last.as_ref() {
                if rl.last_gen != pass_last0.as_ref().map(|r| r.last_gen).unwrap_or(u64::MAX) {
                    let fin = rl.last.finish.as_deref().unwrap_or("");
                    if fin == "error" || fin == "room" {
                        finish = "error".to_string();
                        if fin == "room" {
                            kv_refused = Some("grow");
                        }
                        let err = if fin == "room" {
                            crate::service_core::KV_GROW_ERR.to_string()
                        } else {
                            "the grammar allowed no token to continue the reply; the engine log has the state".to_string()
                        };
                        println!("[server] error: engine reported {err}");
                        body_err = Some(SoloFailure::Request(RequestError::Engine(err)));
                        break 'passes;
                    }
                }
            }

            if reused0.is_none() {
                if let Some(rl) = run_last.as_ref() {
                    if rl.last_gen != pass_last0.as_ref().map(|r| r.last_gen).unwrap_or(u64::MAX) {
                        if let Some(reused) = rl.last.reused {
                            reused0 = Some(reused.min(ids.len()));
                            prompt_ms0 = rl.last.prompt_ms;
                            if prompt_ms0.is_some() {
                                let ms = prompt_ms0.unwrap();
                                st.lock().unwrap().prompt_ms = Some(ms);
                            }
                        }
                    }
                }
            }

            let parser_state = parser.state();
            let buf_empty = parser.buf().is_empty();
            let mut wrap = wrap;
            let mut resumed = resumed;
            let mut asked = asked;
            if drained
                && capped
                && !wrap
                && n - n_pass0 >= pass_cap
                && room_left >= 1
                && !cancel.is_set()
            {
                if parser_state == "reasoning"
                    && budget.is_some_and(|b| thought >= b)
                    && buf_empty
                    && !detok.pending()
                {
                    wrap = true;
                } else {
                    resumed = true;
                }
            }
            if drained
                && soft.as_ref().is_some_and(|s| s.is_set())
                && room_left >= 1
                && !cancel.is_set()
            {
                if parser_state == "reasoning" && buf_empty && !detok.pending() {
                    wrap = true;
                    asked = !over;
                } else {
                    resumed = true;
                }
            }

        let soft_set = soft.as_ref().is_some_and(|s| s.is_set());
        pass_res = Some(PassResult {
            wrap,
            opens,
            ended_thinking,
            resumed,
            looped,
            asked,
            reopened,
            over,
            loop_reason,
            forced_answer_lead,
            rest_of_ctx,
            n_pass0,
            room_left,
            seg,
            parser_state,
            soft_set,
        });
        break 'passes;
    }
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
    }, pass_res)
}
