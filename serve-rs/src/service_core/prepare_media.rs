#[allow(unused_imports)]
use super::*;

impl<T: CoreTokenizer + ControlSource + DetokSource> PrepareCtx<T> {
    pub(super) fn release_images_waiting(&self, held: usize) {
        if let Ok(mut waiting) = self.images_waiting.lock() {
            *waiting = waiting.saturating_sub(held);
        }
    }

    pub(crate) fn count_tokens_with(
        &self,
        req: &Value,
        ensure_loaded: &mut dyn FnMut() -> Result<(), ServerFailure>,
    ) -> Result<usize, String> {
        let (messages, tools, kw) =
            anthropic_to_messages(req, self.anthropic_think_unasked, self.dialect.late_system())?;
        let tool_list: Option<Vec<Value>> = tools.list.as_ref().and_then(|list| list.as_array().cloned());
        let (forced_tools, force) = forced_call(
            req.get("tool_choice").unwrap_or(&Value::Null),
            tool_list.as_ref(),
            Some(&|name: &str| self.dialect.forced_opening(if name.is_empty() { None } else { Some(name) })),
        )?;
        stop_strings(Some(req))?;
        let format = anthropic_format(req)?;
        let mut kwargs: Map<String, Value> = kw.as_object().cloned().unwrap_or_default();
        kwargs.extend(self.dialect.format_kwargs(format.as_ref().unwrap_or(&Value::Null)));
        let media = media_of(&messages);
        if !media.is_empty() {
            let images: Vec<Value> = media
                .iter()
                .filter(|m| m.get("type").and_then(Value::as_str) == Some("image"))
                .map(|m| m.get("source").cloned().unwrap_or(Value::Null))
                .collect();
            if !images.is_empty() {
                self.check_images(&messages, &images)?;
            }
            let videos: Vec<Value> = media
                .iter()
                .filter(|m| m.get("type").and_then(Value::as_str) == Some("video"))
                .cloned()
                .collect();
            if !videos.is_empty() {
                self.check_videos(&videos)?;
                let in_engine = match &self.vision {
                    Some(v) => v.lock().map(|g| g.in_engine).unwrap_or(false),
                    None => false,
                };
                if in_engine {
                    if !self.fifo.acquire_timeout(crate::service_load::LOAD_FIFO_TIMEOUT) {
                        return Err("waiting for the model's turn".to_string());
                    }
                    let loaded = ensure_loaded();
                    self.fifo.release();
                    loaded.map_err(|e| e.message().to_string())?;
                }
                self.video_state_check()?;
            }
            let tools_value: Option<Value> = forced_tools.map(Value::Array);
            return self.count_media_tokens(
                &messages,
                &media,
                tools_value.as_ref(),
                &kwargs,
                force.as_deref(),
                ensure_loaded,
            );
        }
        let tools_value: Option<Value> = forced_tools.map(Value::Array);
        let ids = self.encode_prompt(&messages, tools_value.as_ref(), &kwargs, None, force.as_deref())?;
        Ok(ids.len())
    }

    pub(super) fn count_media_tokens(
        &self,
        messages: &[Value],
        media: &[Value],
        tools: Option<&Value>,
        kwargs: &Map<String, Value>,
        force: Option<&str>,
        ensure_loaded: &mut dyn FnMut() -> Result<(), ServerFailure>,
    ) -> Result<usize, String> {
        let image_count = media
            .iter()
            .filter(|m| m.get("type").and_then(Value::as_str) == Some("image"))
            .count();
        let has_videos = media
            .iter()
            .any(|m| m.get("type").and_then(Value::as_str) == Some("video"));
        let (results, _ms, _emb_guard) = self.encode_items(media, ensure_loaded)?;
        let spliced: Option<Vec<String>> = if !has_videos {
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
        let mut ids = self.encode_prompt(messages, tools, kwargs, spliced.as_deref(), force)?;
        if image_count > 0 {
            let counts: Vec<i64> = results
                .iter()
                .filter_map(|r| match r {
                    crate::media_file::Rows::Image(tokens) => Some(*tokens),
                    crate::media_file::Rows::Video(_) => None,
                })
                .collect();
            ids = self.expand_images(&ids, &counts)?;
        }
        Ok(ids.len())
    }

    pub(super) fn encode_items(
        &self,
        media: &[Value],
        ensure_loaded: &mut dyn FnMut() -> Result<(), ServerFailure>,
    ) -> Result<(Vec<crate::media_file::Rows>, f64, Option<Arc<crate::service_run::EmbeddingsGuard>>), String> {
        const POISONED: &str = "the vision encoder's lock is poisoned";
        let vision = match &self.vision {
            Some(v) => Arc::clone(v),
            None => {
                return Err(
                    "this server was started without image input (--vision), so it cannot read images"
                        .to_string(),
                )
            }
        };
        let image_sources: Vec<String> = media
            .iter()
            .filter(|m| m.get("type").and_then(Value::as_str) == Some("image"))
            .filter_map(|m| m.get("source").and_then(Value::as_str).map(str::to_string))
            .collect();
        let has_videos = media
            .iter()
            .any(|m| m.get("type").and_then(Value::as_str) == Some("video"));

        let (load_image, load_video) = {
            let guard = vision.lock().map_err(|_| POISONED.to_string())?;
            (Arc::clone(&guard.load_image), Arc::clone(&guard.load_video))
        };

        // Fetch all remote/local media bytes OUTSIDE `vision.lock()` so slow URL downloads never
        // stall other requests checking cache/video state or reading local media.
        let mut raw_images: HashMap<String, Vec<u8>> = HashMap::new();
        let mut raw_image_bytes = 0usize;
        for source in &image_sources {
            if !raw_images.contains_key(source.as_str()) {
                let raw = load_image(source.as_str(), Some(&self.image_sources))?;
                raw_image_bytes = raw_image_bytes.saturating_add(raw.len());
                if raw_image_bytes > crate::vision::IMAGE_REQUEST_BYTES {
                    return Err(format!(
                        "the request's images are larger than {} MiB",
                        crate::vision::IMAGE_REQUEST_BYTES >> 20
                    ));
                }
                raw_images.insert(source.clone(), raw);
            }
        }
        let mut raw_videos: Vec<Vec<u8>> = Vec::new();
        let mut video_bytes = 0usize;
        if has_videos {
            for item in media {
                if item.get("type").and_then(Value::as_str) != Some("image") {
                    let source = item.get("source").and_then(Value::as_str).unwrap_or("");
                    let data = load_video(source, Some(&self.image_sources))?;
                    video_bytes += data.len();
                    if video_bytes > crate::vision::VIDEO_REQUEST_BYTES {
                        return Err(format!(
                            "the request's videos are larger than {} MiB",
                            crate::vision::VIDEO_REQUEST_BYTES >> 20
                        ));
                    }
                    raw_videos.push(data);
                }
            }
        }

        let (datas, held): (Vec<Vec<u8>>, usize) = {
            let mut guard = vision.lock().map_err(|_| POISONED.to_string())?;
            let images = if image_sources.is_empty() {
                Vec::new()
            } else {
                guard.ingest_read_images(&image_sources, &raw_images)?
            };
            let mut image_iter = images.into_iter();
            let mut video_iter = raw_videos.into_iter();
            let mut placed: Vec<Vec<u8>> = Vec::with_capacity(media.len());
            let mut counted: HashSet<&str> = HashSet::new();
            let mut source_idx = 0usize;
            let mut held = 0usize;
            for item in media {
                if item.get("type").and_then(Value::as_str) == Some("image") {
                    let data = match image_iter.next() {
                        Some(data) => data,
                        None => return Err("an image place was not read".to_string()),
                    };
                    if let Some(source) = image_sources.get(source_idx) {
                        if counted.insert(source.as_str()) {
                            held += data.len();
                        }
                    }
                    source_idx += 1;
                    placed.push(data);
                } else {
                    let data = match video_iter.next() {
                        Some(data) => data,
                        None => return Err("a video place was not read".to_string()),
                    };
                    held += data.len();
                    placed.push(data);
                }
            }
            (placed, held)
        };

        {
            let mut waiting = self.images_waiting.lock().map_err(|_| POISONED.to_string())?;
            if *waiting + held > crate::vision::IMAGE_WAITING_BYTES {
                return Err("too many images are waiting to be encoded; try again shortly".to_string());
            }
            *waiting += held;
        }

        if !self.fifo.acquire_timeout(crate::service_load::LOAD_FIFO_TIMEOUT) {
            self.release_images_waiting(held);
            return Err("waiting for the model's turn".to_string());
        }
        let outcome = (|| -> Result<(Vec<crate::media_file::Rows>, f64, Option<Arc<crate::service_run::EmbeddingsGuard>>), String> {
            let (in_engine, down) = {
                let guard = vision.lock().map_err(|_| POISONED.to_string())?;
                (guard.in_engine, !guard.alive())
            };
            if in_engine || down {
                ensure_loaded().map_err(|e| e.message().to_string())?;
            }
            let mut guard = vision.lock().map_err(|_| POISONED.to_string())?;
            let started = std::time::Instant::now();
            let (combined, rows) = if has_videos {
                let video_max_tokens = self.video_max_tokens;
                let jobs: Vec<crate::vision::Job> = media
                    .iter()
                    .zip(datas.into_iter())
                    .map(|(item, data)| {
                        let kind = item.get("type").and_then(Value::as_str).unwrap_or("").to_string();
                        let opts = if kind == "image" {
                            None
                        } else {
                            let mut map: std::collections::BTreeMap<String, Value> =
                                std::collections::BTreeMap::new();
                            map.insert("max_tokens".to_string(), json!(video_max_tokens));
                            for key in ["fps", "max_frames"] {
                                if let Some(value) = item.get(key) {
                                    map.insert(key.to_string(), value.clone());
                                }
                            }
                            Some(map)
                        };
                        (kind, data, opts)
                    })
                    .collect();
                guard.encode_media(&jobs)?
            } else {
                guard.encode(&datas)?
            };
            let emb_path = combined.path().to_string_lossy().to_string();
            let guard_obj = Arc::new(crate::service_run::EmbeddingsGuard(emb_path));
            let ms = started.elapsed().as_secs_f64() * 1000.0;
            Ok((rows, ms, Some(guard_obj)))
        })();
        self.fifo.release();
        self.release_images_waiting(held);
        outcome
    }

    pub(super) fn check_images(&self, messages: &[Value], images: &[Value]) -> Result<(), String> {
        self.as_ref().check_images(messages, images)
    }

    pub(super) fn check_videos(&self, videos: &[Value]) -> Result<(), String> {
        self.as_ref().check_videos(videos)
    }

    pub(super) fn video_state_check(&self) -> Result<(), String> {
        self.as_ref().video_state_check()
    }
}
