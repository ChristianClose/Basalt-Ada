#[allow(unused_imports)]
use super::*;

impl<T: CoreTokenizer + ControlSource + DetokSource> ServiceCore<T> {
    pub(crate) fn prepare_ref<'a>(&'a self, literals: &'a [(String, String)]) -> PrepareRef<'a, T> {
        PrepareRef {
            tok: &self.tok,
            dialect: &*self.dialect,
            template: self.template.as_ref(),
            vision: self.vision.as_ref(),
            reasoning_effort: self.reasoning_effort.as_deref(),
            effort_end: self.effort_end,
            literals,
        }
    }

    /// Python's `ServicePrompt._expand_images`: each image's pad expanded to one token per image row; a pad
    /// that does not follow the image's start token is message text, kept as the pad token's literal
    /// encoding. `counts` are the images' token counts in prompt order (Python's `counts`).
    pub fn expand_images(&self, ids: &[u32], counts: &[i64]) -> Result<Vec<u32>, String> {
        self.prepare_ref(&[]).expand_images(ids, counts)
    }

    // ─── the chat request's preparation (Python's `ServicePrompt.prepare`) ───────────────────

    /// A refused image or video, as `_refuse_images` raises it: the request's own 400.
    pub(super) fn client_failure(message: String) -> PrepareFailure {
        PrepareFailure::Request(RequestError::Client(message))
    }

    /// Python's `ServicePrompt.prepare` (`service_prompt.py:240`): render and settle a chat request's
    /// prompt, returning the owned [`ChatPrepared`] — the prompt (text or ids), whether the reply may
    /// think, and the settled answer cap.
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
        self.prepare_ref(&[]).check_images(messages, images)
    }

    pub(super) fn check_videos(&self, videos: &[Value]) -> Result<(), String> {
        self.prepare_ref(&[]).check_videos(videos)
    }

    pub(super) fn video_state_check(&self) -> Result<(), String> {
        self.prepare_ref(&[]).video_state_check()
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
