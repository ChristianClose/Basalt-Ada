#[allow(unused_imports)]
use super::*;

/// Lock-free snapshot of `ServiceCore` prompt/media preparation state, allowing `ServiceUnit::prepare`,
/// `ServiceUnit::count_tokens`, and `ServiceUnit::apply_template` to run template rendering, BPE
/// encoding, media downloads, and vision encoding without holding `ServiceCore`'s mutex.
pub(crate) struct PrepareCtx<T: CoreTokenizer + ControlSource + DetokSource> {
    pub(crate) tok: T,
    pub(crate) dialect: Arc<dyn Dialect + Send + Sync>,
    pub(crate) engine: Arc<dyn EngineFacts>,
    pub(crate) template: Option<ChatTemplate>,
    pub(crate) vision: Option<Arc<Mutex<Vision>>>,
    pub(crate) fifo: Arc<Fifo>,
    pub(crate) image_sources: crate::image_source::ImageSources,
    pub(crate) images_waiting: Arc<Mutex<usize>>,
    pub(crate) fit_max_tokens: bool,
    pub(crate) video_max_tokens: i64,
    pub(crate) reasoning_effort: Option<String>,
    pub(crate) effort_end: bool,
    pub(crate) anthropic_think_unasked: bool,
    pub(crate) literals: Vec<(String, String)>,
}

/// Zero-clone borrowed view over prompt/template/vision fields shared by `ServiceCore` and `PrepareCtx`.
pub(crate) struct PrepareRef<'a, T: CoreTokenizer + ControlSource + DetokSource> {
    pub(crate) tok: &'a T,
    pub(crate) dialect: &'a dyn Dialect,
    pub(crate) template: Option<&'a ChatTemplate>,
    pub(crate) vision: Option<&'a Arc<Mutex<Vision>>>,
    pub(crate) reasoning_effort: Option<&'a str>,
    pub(crate) effort_end: bool,
    pub(crate) literals: &'a [(String, String)],
}

impl<T: CoreTokenizer + ControlSource + DetokSource> PrepareRef<'_, T> {
    pub(crate) fn thinking_on(&self, kwargs: &Map<String, Value>, force: bool) -> bool {
        let banned = matches!(kwargs.get("enable_thinking"), Some(Value::Bool(false)));
        if !banned {
            return true;
        }
        if force {
            return false;
        }
        self.dialect.none_effort()
    }

    pub(crate) fn minimal_off(&self, kwargs: &Map<String, Value>) -> Map<String, Value> {
        let minimal = kwargs.get("reasoning_effort").and_then(|v| v.as_str()) == Some("minimal");
        if !minimal || self.dialect.minimal_effort() {
            return kwargs.clone();
        }
        let mut out = Map::new();
        for (key, value) in kwargs {
            if key != "reasoning_effort" {
                out.insert(key.clone(), value.clone());
            }
        }
        out.insert("enable_thinking".into(), json!(false));
        out
    }

    pub(crate) fn thinking_kwargs(&self, kwargs: &Map<String, Value>) -> Result<Map<String, Value>, String> {
        let kwargs = self.minimal_off(kwargs);
        let Some(default) = self.reasoning_effort else {
            return Ok(kwargs);
        };
        if kwargs.contains_key("reasoning_effort") || kwargs.contains_key("enable_thinking") {
            return Ok(kwargs);
        }
        let mut out = kwargs;
        for (key, value) in effort_kwargs_to_map(&json!(default))? {
            out.insert(key, value);
        }
        Ok(out)
    }

    pub(crate) fn template_args(&self, kwargs: &Map<String, Value>) -> Result<Map<String, Value>, String> {
        let mut kwargs = self.minimal_off(kwargs);
        let effort = kwargs.get("reasoning_effort").cloned().unwrap_or(Value::Null);
        let names_an_effort = !(effort.is_null() || effort.as_str() == Some(""));
        if names_an_effort {
            let level = self.dialect.effort_level(&effort)?;
            kwargs.insert("reasoning_effort".into(), level);
        }
        Ok(self.dialect.template_kwargs(&kwargs))
    }

    pub(crate) fn render_prompt(
        &self,
        messages: &[Value],
        tools: Option<&Value>,
        kwargs: &Map<String, Value>,
    ) -> Result<String, String> {
        let kwargs = self.template_args(kwargs)?;
        let effort = kwargs.get("reasoning_effort").cloned().unwrap_or(Value::Null);
        let off = kwargs.get("enable_thinking").and_then(|v| v.as_bool()) == Some(false);
        let default_effort = effort.is_null()
            || effort
                .as_str()
                .map(|s| s.is_empty() || s == "xhigh" || s == "high")
                .unwrap_or(false);
        let template = self
            .template
            .ok_or_else(|| "a template is required to render a prompt".to_string())?;
        let render = |add_generation_prompt: bool, kw: &Map<String, Value>| -> Result<String, String> {
            template
                .render_slice(messages, tools, add_generation_prompt, kw)
                .map_err(|e| e.message)
        };
        if !self.effort_end || self.dialect.effort_turn().is_empty() || (!off && default_effort) {
            return render(true, &kwargs);
        }
        let base: Map<String, Value> = kwargs
            .iter()
            .filter(|(key, _)| key.as_str() != "reasoning_effort" && key.as_str() != "enable_thinking")
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect();
        let history = render(false, &base)?;
        let full = render(true, &kwargs)?;
        let mine = render(false, &kwargs)?;
        if !full.starts_with(&mine) {
            return Ok(full);
        }
        let tail = if off {
            String::new()
        } else {
            let sentence = match effort.as_str() {
                Some(name) => effort_text(name).unwrap_or_else(|| effort_text("medium").unwrap()),
                None => effort_text("medium").unwrap(),
            };
            self.dialect.effort_turn().replace("{}", sentence)
        };
        Ok(format!("{}{}{}", history, tail, &full[mine.len()..]))
    }

    pub(crate) fn render_text(
        &self,
        messages: &[Value],
        tools: Option<&Value>,
        kwargs: &Map<String, Value>,
    ) -> Result<(String, Vec<(usize, usize)>, Vec<usize>), String> {
        let thinking = self.thinking_on(kwargs, false);
        let (messages, lead) = continued_reply(messages, thinking);
        let (marked, marked_tools, changed) = mark_think_literals(&messages, tools, self.literals);
        let mut prompt = self.render_prompt(&marked, marked_tools.as_ref(), kwargs)?;
        let mut plain = if changed {
            let (unmarked, spans) = unmark_think_literals(&prompt, self.literals);
            prompt = unmarked;
            spans
        } else {
            Vec::new()
        };
        let mut cuts: Vec<usize> = Vec::new();
        if lead.is_empty() {
            return Ok((prompt, plain, cuts));
        }
        let start = prompt.chars().count();
        prompt.push_str(&lead);
        plain.push((start, start + lead.chars().count()));
        if start != 0 {
            cuts.push(start);
        }
        Ok((prompt, plain, cuts))
    }

    pub(crate) fn encode_prompt(
        &self,
        messages: &[Value],
        tools: Option<&Value>,
        kwargs: &Map<String, Value>,
        videos: Option<&[String]>,
        force: Option<&str>,
    ) -> Result<Vec<u32>, String> {
        let kwargs = self.thinking_kwargs(kwargs)?;
        let (mut prompt, mut plain, mut cuts) = self.render_text(messages, tools, &kwargs)?;
        if let Some(videos) = videos {
            let (p, pl, cu) = splice_videos(self.dialect.video_marker(), &prompt, &plain, &cuts, videos)?;
            prompt = p;
            plain = pl;
            cuts = cu;
        }
        let mut ids = self.tok.encode(&prompt, true, &plain, &cuts);
        if let Some(force) = force.filter(|f| !f.is_empty()) {
            if kwargs.get("enable_thinking").and_then(|v| v.as_bool()) == Some(false) {
                let lead = self.dialect.nothink_lead();
                ids.extend(self.tok.encode(&format!("{lead}{force}"), true, &[], &[]));
            }
        }
        Ok(ids)
    }

    pub(crate) fn expand_images(&self, ids: &[u32], counts: &[i64]) -> Result<Vec<u32>, String> {
        let pad_text = self.dialect.image_pad();
        let pad = match self.tok.encode(pad_text, true, &[], &[]).first() {
            Some(&pad) => pad,
            None => return Err("the model's image token does not encode".to_string()),
        };
        let start_text = self.dialect.image_start();
        let start = if start_text.is_empty() {
            None
        } else {
            self.tok.encode(start_text, true, &[], &[]).first().copied()
        };
        let literal = self.tok.encode(pad_text, false, &[], &[]);
        let mut out: Vec<u32> = Vec::with_capacity(ids.len());
        let mut k = 0usize;
        for (j, &t) in ids.iter().enumerate() {
            if t == pad && (start.is_none() || (j > 0 && start == Some(ids[j - 1]))) {
                if k == counts.len() {
                    return refuse_images("the prompt and its images do not match");
                }
                out.extend(self.dialect.image_ids(self.tok, pad, counts[k] as usize));
                k += 1;
            } else if t == pad {
                out.extend(literal.iter().copied());
            } else {
                out.push(t);
            }
        }
        if k != counts.len() {
            return refuse_images("the prompt and its images do not match");
        }
        Ok(out)
    }

    pub(crate) fn check_images(&self, messages: &[Value], images: &[Value]) -> Result<(), String> {
        if self.vision.is_none() {
            return refuse_images(
                "this server was started without image input (--vision), so it cannot read images",
            );
        }
        let system: Vec<Value> = messages
            .iter()
            .filter(|m| m.get("role").and_then(Value::as_str) == Some("system"))
            .cloned()
            .collect();
        if !crate::frontend::images_of(&system).is_empty() {
            return refuse_images("a system prompt cannot hold an image");
        }
        if !images.iter().all(crate::qwen4::is_truthy) {
            return refuse_images(crate::image_source::IMAGE.usage);
        }
        Ok(())
    }

    pub(crate) fn check_videos(&self, videos: &[Value]) -> Result<(), String> {
        if self.vision.is_none() {
            return refuse_images(
                "this server was started without image input (--vision), so it cannot read videos",
            );
        }
        if self.dialect.video_pad().is_empty() {
            return refuse_images("this model reads no video");
        }
        for item in videos {
            let role = item.get("role").and_then(Value::as_str).unwrap_or("");
            if role == "system" {
                return refuse_images("a system prompt cannot hold a video");
            }
            if role == "tool" {
                return refuse_images("a tool result cannot hold a video");
            }
            let has_source = item.get("source").map(crate::qwen4::is_truthy).unwrap_or(false);
            if !has_source {
                return refuse_images(crate::image_source::VIDEO.usage);
            }
            if let Some(fps) = item.get("fps").filter(|v| !v.is_null()) {
                let bad = fps.is_boolean()
                    || !fps.is_number()
                    || !fps.as_f64().map(|v| v > 0.0 && v <= 60.0).unwrap_or(false);
                if bad {
                    return refuse_images(&format!(
                        "a video's fps must be a number above 0 and at most 60, not {}",
                        crate::qwen4::py_repr(fps)
                    ));
                }
            }
            if let Some(frames) = item.get("max_frames").filter(|v| !v.is_null()) {
                let bad = frames.is_boolean()
                    || !(frames.is_i64() || frames.is_u64())
                    || !frames.as_i64().map(|v| v >= 4 && v <= 768).unwrap_or(false);
                if bad {
                    return refuse_images(&format!(
                        "a video's max_frames must be a whole number from 4 to 768, not {}",
                        crate::qwen4::py_repr(frames)
                    ));
                }
            }
        }
        Ok(())
    }

    pub(crate) fn video_state_check(&self) -> Result<(), String> {
        let state = self
            .vision
            .and_then(|v| v.lock().ok().and_then(|g| g.video_state()))
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "off its encoder has not said whether it reads video".to_string());
        if !state.starts_with("on") {
            let reason: String = state.chars().skip(4).collect();
            return refuse_images(&format!("this server cannot read video: {}", reason.trim()));
        }
        Ok(())
    }
}

impl<T: CoreTokenizer + ControlSource + DetokSource> PrepareCtx<T> {
    pub(crate) fn as_ref(&self) -> PrepareRef<'_, T> {
        PrepareRef {
            tok: &self.tok,
            dialect: &*self.dialect,
            template: self.template.as_ref(),
            vision: self.vision.as_ref(),
            reasoning_effort: self.reasoning_effort.as_deref(),
            effort_end: self.effort_end,
            literals: &self.literals,
        }
    }

    pub(crate) fn thinking_on(&self, kwargs: &Map<String, Value>, force: bool) -> bool {
        self.as_ref().thinking_on(kwargs, force)
    }

    pub(crate) fn thinking_kwargs(&self, kwargs: &Map<String, Value>) -> Result<Map<String, Value>, String> {
        self.as_ref().thinking_kwargs(kwargs)
    }

    pub(crate) fn render_text(
        &self,
        messages: &[Value],
        tools: Option<&Value>,
        kwargs: &Map<String, Value>,
    ) -> Result<(String, Vec<(usize, usize)>, Vec<usize>), String> {
        self.as_ref().render_text(messages, tools, kwargs)
    }

    pub(crate) fn encode_prompt(
        &self,
        messages: &[Value],
        tools: Option<&Value>,
        kwargs: &Map<String, Value>,
        videos: Option<&[String]>,
        force: Option<&str>,
    ) -> Result<Vec<u32>, String> {
        self.as_ref().encode_prompt(messages, tools, kwargs, videos, force)
    }

    pub(crate) fn expand_images(&self, ids: &[u32], counts: &[i64]) -> Result<Vec<u32>, String> {
        self.as_ref().expand_images(ids, counts)
    }

    pub(crate) fn apply_template(&self, req: &Value) -> Result<String, String> {
        let (messages, tools, kw) = self.dialect.openai_to_messages(req)?;
        let tool_choice = req.get("tool_choice").unwrap_or(&Value::Null);
        let (tools, _force) = forced_call(
            tool_choice,
            tools.as_ref(),
            Some(&|name: &str| self.dialect.forced_opening(if name.is_empty() { None } else { Some(name) })),
        )?;
        let response_format = req.get("response_format");
        check_format(response_format)?;
        let mut kwargs: Map<String, Value> = kw.as_object().cloned().unwrap_or_default();
        kwargs.extend(self.dialect.format_kwargs(response_format.unwrap_or(&Value::Null)));
        let kwargs = self.thinking_kwargs(&kwargs)?;
        let tools_value: Option<Value> = tools.map(Value::Array);
        let (prompt, _, _) = self.render_text(&messages, tools_value.as_ref(), &kwargs)?;
        Ok(prompt)
    }

    pub(crate) fn context_or_starting(&self) -> Result<i64, PrepareFailure> {
        const ENGINE_STARTING: &str = "the engine is starting (a minute or two); try again shortly";
        let ctx = self.engine.max_context();
        if ctx > 0 {
            return Ok(ctx as i64);
        }
        if self.engine.starting() {
            return Err(PrepareFailure::Starting(ENGINE_STARTING.to_string()));
        }
        let known = self.engine.known_ctx();
        if known > 0 {
            return Ok(known as i64);
        }
        Err(PrepareFailure::Starting(ENGINE_STARTING.to_string()))
    }

    pub(crate) fn prepare_with(
        &self,
        args: &ChatPrepareArgs,
        ensure_loaded: &mut dyn FnMut() -> Result<(), ServerFailure>,
    ) -> Result<ChatPrepared, PrepareFailure> {
        let kwargs = self
            .thinking_kwargs(args.kwargs)
            .map_err(ServiceCore::<T>::client_failure)?;
        let media = media_of(args.messages);
        if media.is_empty() && self.engine.takes_text() {
            return self.prepare_text(args.messages, args.tools, &kwargs, args.max_new, args.force);
        }
        let (ids, embeddings) =
            self.prompt_ids_with(args.messages, args.tools, &kwargs, args.force, &media, ensure_loaded)?;
        self.fit(ids, &kwargs, args.max_new, args.force, embeddings)
    }

    pub(super) fn prepare_text(
        &self,
        messages: &[Value],
        tools: Option<&Value>,
        kwargs: &Map<String, Value>,
        max_new: i64,
        force: Option<&str>,
    ) -> Result<ChatPrepared, PrepareFailure> {
        let (text, plain, cuts) = self
            .render_text(messages, tools, kwargs)
            .map_err(ServiceCore::<T>::client_failure)?;
        let force_set = force.is_some_and(|f| !f.is_empty());
        let thinking_off = kwargs.get("enable_thinking").and_then(|v| v.as_bool()) == Some(false);
        let tail = match force.filter(|f| !f.is_empty()) {
            Some(f) if thinking_off => format!("{}{}", self.dialect.nothink_lead(), f),
            _ => String::new(),
        };
        let ctx = self.context_or_starting()?;
        let unset = max_new <= 0;
        let max_new = if unset { ctx - CTX_SLACK } else { max_new };
        let clip = unset || self.fit_max_tokens;
        let asked = self.fit_max_tokens && !unset;
        let plain: Vec<(i64, i64)> = plain.into_iter().map(|(a, b)| (a as i64, b as i64)).collect();
        let cuts: Vec<i64> = cuts.into_iter().map(|c| c as i64).collect();
        Ok(ChatPrepared {
            prompt: ChatPrompt::Text {
                text: format!("{text}{tail}"),
                plain,
                cuts,
                tail,
                clip,
                asked,
            },
            thinking: self.thinking_on(kwargs, force_set),
            max_new,
            embeddings: None,
        })
    }

    pub(super) fn prompt_ids_with(
        &self,
        messages: &[Value],
        tools: Option<&Value>,
        kwargs: &Map<String, Value>,
        force: Option<&str>,
        media: &[Value],
        ensure_loaded: &mut dyn FnMut() -> Result<(), ServerFailure>,
    ) -> Result<(Vec<u32>, Option<Arc<crate::service_run::EmbeddingsGuard>>), PrepareFailure> {
        let images: Vec<Value> = media
            .iter()
            .filter(|m| m.get("type").and_then(Value::as_str) == Some("image"))
            .map(|m| m.get("source").cloned().unwrap_or(Value::Null))
            .collect();
        let videos: Vec<Value> = media
            .iter()
            .filter(|m| m.get("type").and_then(Value::as_str) == Some("video"))
            .cloned()
            .collect();
        if !images.is_empty() {
            self.check_images(messages, &images)
                .map_err(ServiceCore::<T>::client_failure)?;
        }
        if !videos.is_empty() {
            self.check_videos(&videos)
                .map_err(ServiceCore::<T>::client_failure)?;
            let in_engine = match &self.vision {
                Some(v) => v.lock().map(|g| g.in_engine).unwrap_or(false),
                None => false,
            };
            if in_engine {
                if !self.fifo.acquire_timeout(crate::service_load::LOAD_FIFO_TIMEOUT) {
                    return Err(ServiceCore::<T>::client_failure("waiting for the model's turn".to_string()));
                }
                let loaded = ensure_loaded();
                self.fifo.release();
                loaded.map_err(|e| {
                    PrepareFailure::Request(RequestError::Engine(e.message().to_string()))
                })?;
            }
            self.video_state_check()
                .map_err(ServiceCore::<T>::client_failure)?;
        }
        if media.is_empty() {
            let ids = self
                .encode_prompt(messages, tools, kwargs, None, force)
                .map_err(ServiceCore::<T>::client_failure)?;
            return Ok((ids, None));
        }
        let (results, _ms, embeddings) = self
            .encode_items(media, ensure_loaded)
            .map_err(ServiceCore::<T>::client_failure)?;
        let spliced: Option<Vec<String>> = if videos.is_empty() {
            None
        } else {
            Some(
                results
                    .iter()
                    .filter_map(|r| match r {
                        crate::media_file::Rows::Video(video) => {
                            Some(self.dialect.video_text(&video.times, video.rows as usize))
                        }
                        crate::media_file::Rows::Image(_) => None,
                    })
                    .collect(),
            )
        };
        let mut ids = self
            .encode_prompt(messages, tools, kwargs, spliced.as_deref(), force)
            .map_err(ServiceCore::<T>::client_failure)?;
        if !images.is_empty() {
            let counts: Vec<i64> = results
                .iter()
                .filter_map(|r| match r {
                    crate::media_file::Rows::Image(tokens) => Some(*tokens),
                    crate::media_file::Rows::Video(_) => None,
                })
                .collect();
            ids = self
                .expand_images(&ids, &counts)
                .map_err(ServiceCore::<T>::client_failure)?;
        }
        Ok((ids, embeddings))
    }

    pub(super) fn fit(
        &self,
        ids: Vec<u32>,
        kwargs: &Map<String, Value>,
        max_new: i64,
        force: Option<&str>,
        embeddings: Option<Arc<crate::service_run::EmbeddingsGuard>>,
    ) -> Result<ChatPrepared, PrepareFailure> {
        let ctx = self.context_or_starting()?;
        let n = ids.len() as i64;
        let room = ctx - CTX_SLACK - n;
        let unset = max_new <= 0;
        let max_new = if unset || (self.fit_max_tokens && room < 1) {
            if room < 1 {
                return Err(PrepareFailure::Request(RequestError::Overflow(room_error(n, ctx))));
            }
            room
        } else if max_new > room {
            if !self.fit_max_tokens {
                return Err(PrepareFailure::Request(RequestError::Overflow(overflow_error(
                    n, max_new, ctx,
                ))));
            }
            log_shortening(max_new, room, n, ctx);
            room.max(1)
        } else {
            max_new
        };
        Ok(ChatPrepared {
            prompt: ChatPrompt::Ids(ids),
            thinking: self.thinking_on(kwargs, force.is_some_and(|f| !f.is_empty())),
            max_new,
            embeddings,
        })
    }

}
