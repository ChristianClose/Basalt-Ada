#[allow(unused_imports)]
use super::*;

impl<T: CoreTokenizer + ControlSource + DetokSource> ServiceCore<T> {
    /// Python's `RawRoutes._count_tokens` (the text half): Anthropic's token count — how many tokens the
    /// request's prompt encodes to, without generating a reply. The conversion mirrors the chat path's
    /// (`anthropic_to_messages` with the server's own thinking default and the dialect's late-system
    /// placement), then `forced_call` / `stop_strings` / `anthropic_format` exactly as the route does.
    /// The media half (`count_media_tokens`, which encodes images and videos through the vision engine)
    /// is not wired yet, so a request carrying media is refused.
    pub fn count_tokens(&mut self, req: &Value) -> Result<usize, String> {
        let (messages, tools, kw) =
            anthropic_to_messages(req, self.anthropic_think_unasked, self.dialect.late_system())?;
        let tool_list: Option<Vec<Value>> = tools.list.as_ref().and_then(|list| list.as_array().cloned());
        // The dialect's own forced opening; forced_call's `opening` takes the name as text, empty where
        // Python's is None. A tool choice the request cannot honour is the request's own 400.
        let (forced_tools, force) = forced_call(
            req.get("tool_choice").unwrap_or(&Value::Null),
            tool_list.as_ref(),
            Some(&|name: &str| self.dialect.forced_opening(if name.is_empty() { None } else { Some(name) })),
        )?;
        // The same 400 as the request itself.
        stop_strings(Some(req))?;
        // The schema the prompt states is counted too.
        let format = anthropic_format(req)?;
        let mut kwargs: Map<String, Value> = kw.as_object().cloned().unwrap_or_default();
        kwargs.extend(self.dialect.format_kwargs(format.as_ref().unwrap_or(&Value::Null)));
        // Python's `_prompt_ids` gates media before rendering: a request whose images cannot reach the
        // prompt is refused (no vision engine, a system image, an empty source), and a video likewise
        // (`_check_videos` for each, then `_video_state_check` once the engine has run). What follows the
        // gates is Python's `count_media_tokens`: the encode, the videos' spliced text, the prompt's
        // render and the images' pad expansion, counted even for an over-context prompt.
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
                // Python's `_prompt_ids`: when the vision encoder is in the engine (`--vision dynamic`),
                // the engine must be loaded so its encoder can answer the video state check.
                let in_engine = match &self.vision {
                    Some(v) => v.lock().map(|g| g.in_engine).unwrap_or(false),
                    None => false,
                };
                if in_engine {
                    if !self.fifo.acquire_timeout(crate::service_load::LOAD_FIFO_TIMEOUT) {
                        return Err("waiting for the model's turn".to_string());
                    }
                    let loaded = self.ensure_loaded();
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
            );
        }
        let tools_value: Option<Value> = forced_tools.map(Value::Array);
        let ids = self.encode_prompt(&messages, tools_value.as_ref(), &kwargs, None, force.as_deref())?;
        Ok(ids.len())
    }

    /// Python's `drop_embeddings`: unlink this request's image embeddings file if it is still there. A run
    /// removes it at the end; a request whose client left before the run began ends here.
    pub(super) fn drop_embeddings(&mut self) {
        let path = self.embeddings.borrow_mut().take();
        if let Some(path) = path {
            let _ = std::fs::remove_file(path);
        }
    }

    /// Give `held` bytes back to the images-waiting budget (Python's `finally: self.images_waiting -= held`).
    pub(super) fn release_images_waiting(&self, held: usize) {
        if let Ok(mut waiting) = self.images_waiting.lock() {
            *waiting = waiting.saturating_sub(held);
        }
    }

    /// Python's `ServicePrompt.count_media_tokens`: count even an over-context prompt. No generation will
    /// consume the embeddings. The gates (`_check_images`, `_check_videos`, `_video_state_check`) run before
    /// this, in [`ServiceCore::count_tokens`], as `_prompt_ids` runs them before `_encode_media`; what is
    /// left is the encode, the videos' spliced text, the prompt's render and the images' pad expansion,
    /// with the embeddings file dropped whatever happens (Python's `finally`).
    pub(super) fn count_media_tokens(
        &mut self,
        messages: &[Value],
        media: &[Value],
        tools: Option<&Value>,
        kwargs: &Map<String, Value>,
        force: Option<&str>,
    ) -> Result<usize, String> {
        // Python's `self.embeddings.path = None`: a fresh file for this count, whatever the last request left.
        *self.embeddings.borrow_mut() = None;
        let image_count = media
            .iter()
            .filter(|m| m.get("type").and_then(Value::as_str) == Some("image"))
            .count();
        let has_videos = media
            .iter()
            .any(|m| m.get("type").and_then(Value::as_str) == Some("video"));
        let result = (|| -> Result<usize, String> {
            let (results, _ms) = self.encode_items(media)?;
            // Each video's marker becomes its groups' text before the prompt is tokenized.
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
        })();
        self.drop_embeddings();
        result
    }

    /// Python's `ServicePrompt._encode_items`: read the request's images and videos and encode them into one
    /// embeddings file (setting [`ServiceCore::embeddings`]'s path), in prompt order; return each item's
    /// result (an image's token count, a video's [`crate::media_file::VideoRows`]) and the milliseconds the
    /// encode took. The read happens before the fifo (a slow source must not hold the turn); the encode
    /// happens under it (the encoder and a running engine must not use the GPU together), with the
    /// images-waiting budget checked and released around both. A refusal is the `Err` for the caller to
    /// render.
    pub(super) fn encode_items(&mut self, media: &[Value]) -> Result<(Vec<crate::media_file::Rows>, f64), String> {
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

        // Read the request's media before the fifo: a slow source must not hold the turn. Videos are read
        // one at a time and capped by VIDEO_REQUEST_BYTES. `held` is what the images-waiting budget
        // charges: each distinct image source once (Python dedupes the repeated objects `read` returns;
        // Rust's `read` clones, so dedupe by source) plus every video.
        let (datas, held): (Vec<Vec<u8>>, usize) = {
            let mut guard = vision.lock().map_err(|_| POISONED.to_string())?;
            let images = if image_sources.is_empty() {
                Vec::new()
            } else {
                guard.read(&image_sources, Some(&self.image_sources))?
            };
            let mut image_iter = images.into_iter();
            let mut placed: Vec<Vec<u8>> = Vec::with_capacity(media.len());
            let mut counted: HashSet<&str> = HashSet::new();
            let mut source_idx = 0usize;
            let mut video_bytes = 0usize;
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
                    let source = item.get("source").and_then(Value::as_str).unwrap_or("");
                    let data = guard.read_video(source, Some(&self.image_sources))?;
                    video_bytes += data.len();
                    held += data.len();
                    if video_bytes > crate::vision::VIDEO_REQUEST_BYTES {
                        return Err(format!(
                            "the request's videos are larger than {} MiB",
                            crate::vision::VIDEO_REQUEST_BYTES >> 20
                        ));
                    }
                    placed.push(data);
                }
            }
            (placed, held)
        };

        // Python's `images_waiting` budget: too many decoded images across every request is the model's
        // busy, not a queue behind an unbounded pile.
        {
            let mut waiting = self.images_waiting.lock().map_err(|_| POISONED.to_string())?;
            if *waiting + held > crate::vision::IMAGE_WAITING_BYTES {
                return Err("too many images are waiting to be encoded; try again shortly".to_string());
            }
            *waiting += held;
        }

        // Encode under the fifo: the encoder and a running engine must not use the GPU together. The budget
        // is returned whatever happens (Python's `finally`).
        if !self.fifo.acquire_timeout(crate::service_load::LOAD_FIFO_TIMEOUT) {
            self.release_images_waiting(held);
            return Err("waiting for the model's turn".to_string());
        }
        let outcome = (|| -> Result<(Vec<crate::media_file::Rows>, f64), String> {
            let (in_engine, down) = {
                let guard = vision.lock().map_err(|_| POISONED.to_string())?;
                (guard.in_engine, !guard.alive())
            };
            // Python's `if getattr(self.vision, "in_engine", False) or self._vision_down(): ensure_loaded()`.
            if in_engine || down {
                self.ensure_loaded().map_err(|e| e.message().to_string())?;
            }
            let mut guard = vision.lock().map_err(|_| POISONED.to_string())?;
            let started = std::time::Instant::now();
            let (combined, rows) = if has_videos {
                let video_max_tokens = self.video_max_tokens;
                let jobs: Vec<crate::vision::Job> = media
                    .iter()
                    .zip(datas.iter())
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
                        (kind, data.clone(), opts)
                    })
                    .collect();
                guard.encode_media(&jobs)?
            } else {
                guard.encode(&datas)?
            };
            *self.embeddings.borrow_mut() = Some(combined.path().to_string_lossy().to_string());
            let ms = started.elapsed().as_secs_f64() * 1000.0;
            Ok((rows, ms))
        })();
        self.fifo.release();
        self.release_images_waiting(held);
        outcome
    }

    /// Python's `effort_tiers`'s `request` closure: the kwargs a probe conversation renders with for a tier
    /// spelling, and the rendered prompt (`None`: the template refuses it).
    pub(super) fn request_probe(&mut self, probe: &[Value], spelling: Option<&str>) -> (Map<String, Value>, Option<String>) {
        let base = match spelling {
            Some(spelling) => effort_kwargs_to_map(&json!(spelling)).unwrap_or_default(),
            None => Map::new(),
        };
        let kwargs = self.thinking_kwargs(&base).unwrap_or(base);
        match self.render_text(probe, None, &kwargs) {
            Ok((prompt, _, _)) => (kwargs, Some(prompt)),
            Err(_) => (kwargs, None),
        }
    }

    /// Python's `ServicePrompt.effort_tiers`: (the supported efforts, the default effort) of this model, read from
    /// what its template does with each. Every client tier and `none` takes the request's path on a probe
    /// conversation; tiers that render the same prompt are one level. The result is cached per server default.
    pub fn effort_tiers(&mut self) -> (Vec<String>, Option<String>) {
        if !self.dialect.caps().supports_reasoning_effort {
            return (vec!["none".to_string()], None);
        }
        if let Some((cached_key, cached)) = &self.effort_probe {
            if cached_key == &self.reasoning_effort {
                return cached.clone();
            }
        }
        let probe = vec![json!({"role": "user", "content": "hi"})];
        let mut levels: Vec<(String, String)> = Vec::new(); // rendered prompt -> level name, highest first
        for tier in EFFORT_TIERS {
            let (kwargs, rendered) = self.request_probe(&probe, Some(tier));
            let thinking_off = kwargs.get("enable_thinking").and_then(|v| v.as_bool()) == Some(false);
            let rendered = match (rendered, thinking_off) {
                (Some(rendered), false) => rendered,
                _ => continue,
            };
            let eff = kwargs.get("reasoning_effort").cloned().unwrap_or(Value::Null);
            let names_an_effort = !(eff.is_null() || eff.as_str() == Some(""));
            let native = if names_an_effort {
                self.dialect.effort_level(&eff).unwrap_or(Value::Null)
            } else {
                json!(tier)
            };
            let label = match native.as_str() {
                Some(name) if EFFORT_TIERS.contains(&name) => name.to_string(),
                _ => tier.to_string(),
            };
            if !levels.iter().any(|(seen, _)| seen == &rendered) {
                levels.push((rendered, label));
            }
        }
        let (kwargs, rendered) = self.request_probe(&probe, None);
        let thinking_off = kwargs.get("enable_thinking").and_then(|v| v.as_bool()) == Some(false);
        let mut default = if thinking_off {
            Some("none".to_string())
        } else {
            rendered.as_ref().and_then(|r| levels.iter().find(|(seen, _)| seen == r).map(|(_, label)| label.clone()))
        };
        let (_, none_rendered) = self.request_probe(&probe, Some("none"));
        let none_same = self.dialect.none_effort()
            && none_rendered
                .as_ref()
                .map(|r| levels.iter().any(|(seen, _)| seen == r))
                .unwrap_or(false);
        if none_same && default.as_deref() == Some("none") {
            if let Some(rendered) = &none_rendered {
                if let Some((_, label)) = levels.iter().find(|(seen, _)| seen == rendered) {
                    default = Some(label.clone());
                }
            }
        }
        let mut supported: Vec<String> = levels.into_iter().map(|(_, label)| label).collect();
        if !none_same {
            supported.push("none".to_string());
        }
        let result = (supported, default);
        self.effort_probe = Some((self.reasoning_effort.clone(), result.clone()));
        result
    }

    /// Python's `ServicePrompt.supported_efforts`.
    pub fn supported_efforts(&mut self) -> Vec<String> {
        self.effort_tiers().0
    }

    /// Python's `ServicePrompt.default_effort`.
    pub fn default_effort(&mut self) -> Option<String> {
        self.effort_tiers().1
    }

    /// Python's `ServicePrompt.reasoning_entry`: the `reasoning` object of this model's row in /v1/models.
    pub fn reasoning_entry(&mut self) -> Map<String, Value> {
        let (supported, default) = self.effort_tiers();
        let mut out = Map::new();
        out.insert("supported_efforts".into(), json!(supported));
        out.insert(
            "default_effort".into(),
            match default {
                Some(default) => json!(default),
                None => Value::Null,
            },
        );
        out
    }
}
