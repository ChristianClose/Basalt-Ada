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
        let ctx = self.prepare_ctx();
        ctx.count_tokens_with(req, &mut || self.ensure_loaded())
    }

    /// Python's `drop_embeddings`: unlink this request's image embeddings file if it is still there. A run
    /// removes it at the end; a request whose client left before the run began ends here.
    pub(super) fn drop_embeddings(&mut self) {
        self.emb_guard = None;
        let path = self.embeddings.borrow_mut().take();
        if let Some(path) = path {
            let _ = std::fs::remove_file(path);
        }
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
