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
        *self.embeddings.borrow_mut() = None;
        self.emb_guard = None;
        let ctx = self.prepare_ctx();
        let prepared = ctx.prepare_with(args, &mut || self.ensure_loaded())?;
        if let Some(guard) = &prepared.embeddings {
            *self.embeddings.borrow_mut() = Some(guard.0.clone());
            self.emb_guard = Some(Arc::clone(guard));
        }
        Ok(prepared)
    }

    pub(crate) fn prepare_ctx(&mut self) -> PrepareCtx<T> {
        let literals = self.literals();
        PrepareCtx {
            tok: self.tok.clone(),
            dialect: Arc::clone(&self.dialect),
            engine: Arc::clone(&self.engine),
            template: self.template.clone(),
            vision: self.vision.clone(),
            fifo: Arc::clone(&self.fifo),
            image_sources: self.image_sources.clone(),
            images_waiting: Arc::clone(&self.images_waiting),
            fit_max_tokens: self.fit_max_tokens,
            video_max_tokens: self.video_max_tokens,
            reasoning_effort: self.reasoning_effort.clone(),
            effort_end: self.effort_end,
            anthropic_think_unasked: self.anthropic_think_unasked,
            literals,
        }
    }

    pub fn apply_template(&mut self, req: &Value) -> Result<String, String> {
        self.prepare_ctx().apply_template(req)
    }

    pub(super) fn check_images(&self, messages: &[Value], images: &[Value]) -> Result<(), String> {
        PrepareCtx {
            tok: self.tok.clone(),
            dialect: Arc::clone(&self.dialect),
            engine: Arc::clone(&self.engine),
            template: self.template.clone(),
            vision: self.vision.clone(),
            fifo: Arc::clone(&self.fifo),
            image_sources: self.image_sources.clone(),
            images_waiting: Arc::clone(&self.images_waiting),
            fit_max_tokens: self.fit_max_tokens,
            video_max_tokens: self.video_max_tokens,
            reasoning_effort: self.reasoning_effort.clone(),
            effort_end: self.effort_end,
            anthropic_think_unasked: self.anthropic_think_unasked,
            literals: Vec::new(),
        }
        .check_images(messages, images)
    }

    pub(super) fn check_videos(&self, videos: &[Value]) -> Result<(), String> {
        PrepareCtx {
            tok: self.tok.clone(),
            dialect: Arc::clone(&self.dialect),
            engine: Arc::clone(&self.engine),
            template: self.template.clone(),
            vision: self.vision.clone(),
            fifo: Arc::clone(&self.fifo),
            image_sources: self.image_sources.clone(),
            images_waiting: Arc::clone(&self.images_waiting),
            fit_max_tokens: self.fit_max_tokens,
            video_max_tokens: self.video_max_tokens,
            reasoning_effort: self.reasoning_effort.clone(),
            effort_end: self.effort_end,
            anthropic_think_unasked: self.anthropic_think_unasked,
            literals: Vec::new(),
        }
        .check_videos(videos)
    }

    pub(super) fn video_state_check(&self) -> Result<(), String> {
        PrepareCtx {
            tok: self.tok.clone(),
            dialect: Arc::clone(&self.dialect),
            engine: Arc::clone(&self.engine),
            template: self.template.clone(),
            vision: self.vision.clone(),
            fifo: Arc::clone(&self.fifo),
            image_sources: self.image_sources.clone(),
            images_waiting: Arc::clone(&self.images_waiting),
            fit_max_tokens: self.fit_max_tokens,
            video_max_tokens: self.video_max_tokens,
            reasoning_effort: self.reasoning_effort.clone(),
            effort_end: self.effort_end,
            anthropic_think_unasked: self.anthropic_think_unasked,
            literals: Vec::new(),
        }
        .video_state_check()
    }

    pub fn video_on(&self) -> bool {
        let Some(vision) = self.vision.as_ref() else {
            return false;
        };
        if self.dialect.video_pad().is_empty() {
            return false;
        }
        let vision = vision.lock().unwrap_or_else(|e| e.into_inner());
        vision
            .video_state()
            .is_some_and(|state| state.starts_with("on"))
    }
}
