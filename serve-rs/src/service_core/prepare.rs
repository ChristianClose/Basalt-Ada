#[allow(unused_imports)]
use super::*;

impl<T: CoreTokenizer + ControlSource + DetokSource> ServiceCore<T> {
    /// Python's `ServicePrompt._expand_images`: each image's pad expanded to one token per image row; a pad
    /// that does not follow the image's start token is message text, kept as the pad token's literal
    /// encoding. `counts` are the images' token counts in prompt order (Python's `counts`). More markers
    /// than images, or fewer, refuses, as does a prompt whose pad token does not encode.
    pub fn expand_images(&self, ids: &[u32], counts: &[i64]) -> Result<Vec<u32>, String> {
        let pad_text = self.dialect.image_pad();
        let pad = match self.tok.encode(pad_text, true, &[], &[]).first() {
            Some(&pad) => pad,
            None => return Err("the model's image token does not encode".to_string()),
        };
        // Python's `start = ...[0] if self.dialect.image_start else None`: no start token means every pad
        // is an image row.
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
                out.extend(self.dialect.image_ids(&self.tok, pad, counts[k] as usize));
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

    // ─── the chat request's preparation (Python's `ServicePrompt.prepare`) ───────────────────

    /// A refused image or video, as `_refuse_images` raises it: the request's own 400.
    pub(super) fn client_failure(message: String) -> PrepareFailure {
        PrepareFailure::Request(RequestError::Client(message))
    }

    /// Python's `ServicePrompt.prepare` (`service_prompt.py:240`): render and settle a chat request's
    /// prompt, returning the owned [`ChatPrepared`] — the prompt (text or ids), whether the reply may
    /// think, and the settled answer cap. A text-only prompt goes to the engine as text when the engine
    /// takes text (`_prepare_text`); otherwise — and for any request carrying media — the prompt is
    /// encoded to ids here (`_prompt_ids`) and the cap settled against the context (`_fit`).
    ///
    /// The embeddings file of a media request's images belongs to this request: it is cleared at the
    /// start and kept on success for [`ServiceCore::run`] to consume, and dropped when preparation
    /// fails, as Python's `except BaseException: self.drop_embeddings(); raise` does.
    pub fn prepare(&mut self, args: &ChatPrepareArgs) -> Result<ChatPrepared, PrepareFailure> {
        // Python's `self.embeddings.path = None`: a fresh file for this request, whatever the last left.
        *self.embeddings.borrow_mut() = None;
        // Python's `kwargs = self.thinking_kwargs(kwargs)`.
        let kwargs = self
            .thinking_kwargs(args.kwargs)
            .map_err(|e| Self::client_failure(e))?;
        // Python's `try: return self._prepare(...) except BaseException: self.drop_embeddings(); raise`.
        match self.prepare_dispatch(args.messages, args.tools, &kwargs, args.max_new, args.force) {
            Ok(prepared) => Ok(prepared),
            Err(failure) => {
                self.drop_embeddings();
                Err(failure)
            }
        }
    }

    /// Python's `ServicePrompt._prepare` (`service_prompt.py:298`): the text path when there is no media
    /// and the engine takes text, else the ids path (encode the prompt, then settle the cap).
    pub(super) fn prepare_dispatch(
        &mut self,
        messages: &[Value],
        tools: Option<&Value>,
        kwargs: &Map<String, Value>,
        max_new: i64,
        force: Option<&str>,
    ) -> Result<ChatPrepared, PrepareFailure> {
        let media = media_of(messages);
        if media.is_empty() && self.engine.takes_text() {
            return self.prepare_text(messages, tools, kwargs, max_new, force);
        }
        let ids = self.prompt_ids(messages, tools, kwargs, force, &media)?;
        self.fit(ids, kwargs, max_new, force)
    }

    /// Python's `ServicePrompt._prepare_text` (`service_prompt.py:260`): the engine tokenizes, so the
    /// rendered prompt is sent as it is and the engine settles its count. The cap is a cap (clip: cut to
    /// the room the context leaves) when it was left unset or the server fits caps.
    pub(super) fn prepare_text(
        &mut self,
        messages: &[Value],
        tools: Option<&Value>,
        kwargs: &Map<String, Value>,
        max_new: i64,
        force: Option<&str>,
    ) -> Result<ChatPrepared, PrepareFailure> {
        let (text, plain, cuts) = self
            .render_text(messages, tools, kwargs)
            .map_err(|e| Self::client_failure(e))?;
        // Python's `tail = self.dialect.nothink_lead + force if force and enable_thinking is False else
        // ""`: without thinking the forced opening ends the prompt, so the parser reads it as written.
        let force_set = force.is_some_and(|f| !f.is_empty());
        let thinking_off = kwargs.get("enable_thinking").and_then(|v| v.as_bool()) == Some(false);
        let tail = match force.filter(|f| !f.is_empty()) {
            Some(f) if thinking_off => format!("{}{}", self.dialect.nothink_lead(), f),
            _ => String::new(),
        };
        let ctx = self.context_or_starting()?;
        // Python's `unset = max_new is None or max_new <= 0`; unset takes the rest of the context.
        let unset = max_new <= 0;
        let max_new = if unset { ctx - CTX_SLACK } else { max_new };
        // Python's `clip=unset or self.fit_max_tokens`, and `asked_max_new` when `fit and not unset`.
        let clip = unset || self.fit_max_tokens;
        let asked = self.fit_max_tokens && !unset;
        // The prompt seam reads character offsets as `i64`; `render_text` states them as `usize`.
        let plain: Vec<(i64, i64)> = plain.into_iter().map(|(a, b)| (a as i64, b as i64)).collect();
        let cuts: Vec<i64> = cuts.into_iter().map(|c| c as i64).collect();
        Ok(ChatPrepared {
            prompt: ChatPrompt::Text {
                // Python's `PromptText(self.tok, text + tail, plain, tail, ...)`: the full text is the
                // rendered prompt with its tail; the tail rides separately for the unit to encode apart.
                text: format!("{text}{tail}"),
                plain,
                cuts,
                tail,
                clip,
                asked,
            },
            thinking: self.thinking_on(kwargs, force_set),
            max_new,
        })
    }

    /// Python's `ServicePrompt._prompt_ids` (`service_prompt.py:305`): the media path. The image and
    /// video gates run before any rendering, then the media is encoded, each video's marker spliced to
    /// its groups' text, the prompt rendered, and each image's pad expanded to its rows. A request
    /// carrying no media but an engine that takes ids just renders and encodes. Deviation: Python drops
    /// an unreadable image and retries (`_without_unreadable`); here a refused image is the 400.
    pub(super) fn prompt_ids(
        &mut self,
        messages: &[Value],
        tools: Option<&Value>,
        kwargs: &Map<String, Value>,
        force: Option<&str>,
        media: &[Value],
    ) -> Result<Vec<u32>, PrepareFailure> {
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
            self.check_images(messages, &images).map_err(Self::client_failure)?;
        }
        if !videos.is_empty() {
            self.check_videos(&videos).map_err(Self::client_failure)?;
            // Python's `_prompt_ids`: when the vision encoder is in the engine (`--vision dynamic`), the
            // engine must be loaded so its encoder can answer the video state check.
            let in_engine = match &self.vision {
                Some(v) => v.lock().map(|g| g.in_engine).unwrap_or(false),
                None => false,
            };
            if in_engine {
                if !self.fifo.acquire_timeout(crate::service_load::LOAD_FIFO_TIMEOUT) {
                    return Err(Self::client_failure("waiting for the model's turn".to_string()));
                }
                let loaded = self.ensure_loaded();
                self.fifo.release();
                loaded.map_err(|e| {
                    PrepareFailure::Request(RequestError::Engine(e.message().to_string()))
                })?;
            }
            self.video_state_check().map_err(Self::client_failure)?;
        }
        if media.is_empty() {
            // An engine that takes ids with no media: render and encode, nothing to expand.
            return self
                .encode_prompt(messages, tools, kwargs, None, force)
                .map_err(Self::client_failure);
        }
        // Python's `_encode_media`: read and encode the media into this request's embeddings file.
        let (results, _ms) = self.encode_items(media).map_err(Self::client_failure)?;
        // Each video's marker becomes its groups' text before the prompt is tokenized.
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
            .map_err(Self::client_failure)?;
        if !images.is_empty() {
            let counts: Vec<i64> = results
                .iter()
                .filter_map(|r| match r {
                    crate::media_file::Rows::Image(tokens) => Some(*tokens),
                    crate::media_file::Rows::Video(_) => None,
                })
                .collect();
            ids = self.expand_images(&ids, &counts).map_err(Self::client_failure)?;
        }
        // Python prints the `images=... image_tokens=... media_ms=...` line here; the log line is the
        // service's, and no Rust test asserts it.
        Ok(ids)
    }

    /// Python's `ServicePrompt._fit` (`service_prompt.py:356`): the answer cap settled against the
    /// context. An unset cap takes the room the context leaves; an over-room cap is a 400 unless the
    /// server fits caps, in which case it is shortened to the room and the shortening logged.
    pub(super) fn fit(
        &self,
        ids: Vec<u32>,
        kwargs: &Map<String, Value>,
        max_new: i64,
        force: Option<&str>,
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
        })
    }

    /// Python's `ctx = self.engine.max_context; if ctx <= 0: ...` (`service_prompt.py:265`/`:358`): the
    /// context to plan with, or Python's `EngineStarting` when the engine has none yet — it is starting,
    /// or a failed restart left no known context.
    pub(super) fn context_or_starting(&self) -> Result<i64, PrepareFailure> {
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

    /// Python's `RawRoutes._apply_template`: llama.cpp's /apply-template — the chat template rendered for
    /// the request's `messages` (and optional `tools`, `tool_choice`, `response_format`, `reasoning_effort`,
    /// `chat_template_kwargs`, ...), without generating or taking a slot. The rendered prompt is the answer.
    pub fn apply_template(&mut self, req: &Value) -> Result<String, String> {
        let (messages, tools, kw) = self.dialect.openai_to_messages(req)?;
        let tool_choice = req.get("tool_choice").unwrap_or(&Value::Null);
        // The dialect's own forced opening; forced_call's `opening` takes the name as text, empty where
        // Python's is None.
        let (tools, _force) = forced_call(
            tool_choice,
            tools.as_ref(),
            Some(&|name: &str| self.dialect.forced_opening(if name.is_empty() { None } else { Some(name) })),
        )?;
        let response_format = req.get("response_format");
        check_format(response_format)?;
        // `kw.update(dialect.format_kwargs(response_format))`, then the server's thinking defaults.
        let mut kwargs: Map<String, Value> = kw.as_object().cloned().unwrap_or_default();
        kwargs.extend(self.dialect.format_kwargs(response_format.unwrap_or(&Value::Null)));
        let kwargs = self.thinking_kwargs(&kwargs)?;
        let tools_value: Option<Value> = tools.map(Value::Array);
        let (prompt, _, _) = self.render_text(&messages, tools_value.as_ref(), &kwargs)?;
        Ok(prompt)
    }

    /// Python's `ServicePrompt._check_images`: refuse, before rendering, a request whose images cannot
    /// reach the prompt. The vision engine must exist (a server started `--vision off` reads no images),
    /// a system message cannot hold an image, and every image's source must be present (Python's
    /// `not all(images)` — a missing or empty source is the usage refusal).
    pub(super) fn check_images(&self, messages: &[Value], images: &[Value]) -> Result<(), String> {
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

    /// Python's `video_on`: a video is readable while image input is on, the model reads video,
    /// and the encoder found FFmpeg. The console's `/props` reports it as the `video` modality
    /// and the `basalt` capability.
    pub fn video_on(&self) -> bool {
        // Python: `return self.video_state() is not None` — no vision engine, no video.
        let Some(vision) = self.vision.as_ref() else {
            return false;
        };
        // A model whose dialect states no video pad reads no video.
        if self.dialect.video_pad().is_empty() {
            return false;
        }
        let vision = vision.lock().unwrap_or_else(|e| e.into_inner());
        // Python: `state.startswith("on")` — the encoder answers `"off ..."` when it found no
        // FFmpeg, which reads as not on.
        vision
            .video_state()
            .is_some_and(|state| state.starts_with("on"))
    }

    /// Python's `ServicePrompt._check_videos`: refuse, before anything is read, a request whose videos
    /// cannot reach the prompt. The vision engine must exist (a server started `--vision off` reads no
    /// videos), the model must read video, a system or tool message cannot hold a video, every video's
    /// source must be present, and a part's `fps` / `max_frames` sampling must be in range.
    pub(super) fn check_videos(&self, videos: &[Value]) -> Result<(), String> {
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
            // Python's `not item.get("source")`: a missing or empty source is the usage refusal.
            let has_source = item.get("source").map(crate::qwen4::is_truthy).unwrap_or(false);
            if !has_source {
                return refuse_images(crate::image_source::VIDEO.usage);
            }
            // Python's `fps, frames = item.get("fps"), item.get("max_frames")`, each refused when it is
            // present and not null but not the shape and range the encoder reads: a bool is never a
            // number, fps a number in (0, 60], max_frames a whole number from 4 to 768.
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

    /// Python's `ServicePrompt._video_state_check`: refuse the video when the encoder process reads none
    /// (no FFmpeg found); the reason is its own. The encoder's video capability, or the default when it
    /// has not said (a sidecar whose engine has not run, so `video_state` is None).
    pub(super) fn video_state_check(&self) -> Result<(), String> {
        // Python's `getattr(self.vision, "video_state", ...)() or "off ..."`: the encoder's video
        // capability, else the default. An empty state is Python's falsy "", so it takes the default too.
        let state = self
            .vision
            .as_ref()
            .and_then(|v| v.lock().ok().and_then(|g| g.video_state()))
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "off its encoder has not said whether it reads video".to_string());
        if !state.starts_with("on") {
            // Python's `state[4:].strip()`: drop the state's on/off prefix, then trim.
            let reason: String = state.chars().skip(4).collect();
            return refuse_images(&format!("this server cannot read video: {}", reason.trim()));
        }
        Ok(())
    }
}
