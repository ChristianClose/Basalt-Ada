#[allow(unused_imports)]
use super::*;

impl<T: CoreTokenizer + ControlSource + DetokSource> ServiceCore<T> {
    /// Python's `load_totals(pricing_cli)`: read the saved lifetime counters + pricing on startup. CLI
    /// flags win: a pricing field is restored from the file only when the CLI did not set it.
    pub fn load_totals(&mut self, pricing_cli: Option<&HashSet<String>>) {
        let path = match &self.totals_path {
            Some(path) => path.clone(),
            None => return,
        };
        let saved = totals_load_file(&path);
        if saved.is_empty() {
            return;
        }
        {
            let _guard = self.status_lock.lock().unwrap();
            let mut live = self.totals.clone();
            live.insert("since".into(), serde_json::json!(self.totals_since as i64));
            live.insert("requests".into(), serde_json::json!(self.requests_done));
            totals_add_saved(&mut live, &saved);
            for key in ["prompt", "reused", "written", "prompt_ms", "decode_ms"] {
                if let Some(value) = live.get(key) {
                    self.totals.insert(key.to_string(), value.clone());
                }
            }
            if let Some(requests) = live.get("requests").and_then(Value::as_i64) {
                self.requests_done = requests;
            }
            if let Some(since) = live.get("since").and_then(Value::as_f64) {
                self.totals_since = since;
            }
        }
        let cli_set: HashSet<String> = pricing_cli.cloned().unwrap_or_default();
        let field_to_cli = [
            ("cost_input_per_million", "cost_in"),
            ("cost_output_per_million", "cost_out"),
            ("cost_cache_write_per_million", "cost_cache_write"),
            ("cost_cache_hit_per_million", "cost_cache_hit"),
        ];
        for (field, cli_name) in field_to_cli {
            if cli_set.contains(cli_name) {
                continue;
            }
            let file_val = match saved.get(field).and_then(Value::as_f64) {
                Some(value) => value,
                None => continue,
            };
            match field {
                "cost_input_per_million" => self.cost_input_per_million = file_val,
                "cost_output_per_million" => self.cost_output_per_million = file_val,
                "cost_cache_write_per_million" => self.cost_cache_write_per_million = Some(file_val),
                "cost_cache_hit_per_million" => self.cost_cache_hit_per_million = Some(file_val),
                _ => {}
            }
        }
    }

    /// Python's `_save_totals()`: write the lifetime counters after a request finishes. Call with
    /// `status_lock` held (the caller holds it; this takes it only for the totals map itself).
    pub fn save_totals(&mut self) {
        let path = match &self.totals_path {
            Some(path) => path.clone(),
            None => return,
        };
        if self.totals_broken {
            return;
        }
        let mut snap = self.totals.clone();
        snap.insert("since".into(), serde_json::json!(self.totals_since as i64));
        snap.insert("requests".into(), serde_json::json!(self.requests_done));
        totals_with_cost(
            &mut snap,
            self.cost_input_per_million,
            self.cost_output_per_million,
            self.cost_cache_write_per_million,
            self.cost_cache_hit_per_million,
        );
        // Save the raw cache rates, not the resolved ones: a None rate stays null in the file so it does
        // not override "same as input" on reload.
        snap.insert(
            "cost_cache_write_per_million".into(),
            self.cost_cache_write_per_million
                .map_or(Value::Null, |v| serde_json::json!(v)),
        );
        snap.insert(
            "cost_cache_hit_per_million".into(),
            self.cost_cache_hit_per_million
                .map_or(Value::Null, |v| serde_json::json!(v)),
        );
        match totals_write_file(&path, &snap) {
            Ok(()) => self.totals_warned = false,
            Err(e) => {
                // An open totals file can block replacement. Try again on the next request, never wait.
                self.totals_broken = e.kind() != std::io::ErrorKind::PermissionDenied;
                if self.totals_broken || !self.totals_warned {
                    self.totals_warned = true;
                    println!("[server] warning: could not write totals to {}: {e}", path.display());
                }
            }
        }
    }

    /// Python's `/api/pricing` (handler.py:707-731) over this service: the price updates applied
    /// under `status_lock` (a null price is Python's `None`, costing at zero —
    /// serve/totals.py:130-132), the totals file rewritten when one is configured
    /// (`if shown.totals_path`), and the totals body Python's `_json` answers — the window's
    /// counts with the prices and the computed cost folded in.
    pub fn set_pricing(&mut self, updates: &[(String, Option<f64>)]) -> Map<String, Value> {
        // The lock is cloned off `self` so the guard borrows a local, not the service: Python
        // holds `status_lock` across `_save_totals`, and `save_totals` takes `&mut self`
        // (`service_finish` clones the lock the same way).
        let lock = Arc::clone(&self.status_lock);
        let _guard = lock.lock().unwrap();
        for (field, value) in updates {
            match field.as_str() {
                // Python's `or 0`: a null price costs at zero.
                "cost_input_per_million" => self.cost_input_per_million = value.unwrap_or(0.0),
                "cost_output_per_million" => self.cost_output_per_million = value.unwrap_or(0.0),
                "cost_cache_write_per_million" => self.cost_cache_write_per_million = *value,
                "cost_cache_hit_per_million" => self.cost_cache_hit_per_million = *value,
                _ => {}
            }
        }
        self.save_totals();
        // Python: `{"since": int(totals_since), "requests": requests_done, **totals}` with
        // `totals_with_cost` folded in. The `int()` truncation is `as i64`'s.
        let mut totals = Map::new();
        totals.insert("since".to_string(), json!(self.totals_since as i64));
        totals.insert("requests".to_string(), json!(self.requests_done));
        for (key, value) in &self.totals {
            totals.insert(key.clone(), value.clone());
        }
        totals_with_cost(
            &mut totals,
            self.cost_input_per_million,
            self.cost_output_per_million,
            self.cost_cache_write_per_million,
            self.cost_cache_hit_per_million,
        );
        totals
    }

    /// Python's `/api/totals-reset` (handler.py:733-745) over this service: the totals file moved
    /// aside, the counts zeroed, the window restarted at now and the file rewritten; the answer
    /// names the file the old window went to, null when there was none. `Err` is the 400 for a
    /// service without a totals file (Python's `if not shown.totals_path`) or the file move's
    /// failure (Python's uncaught `OSError`).
    pub fn reset_totals(&mut self) -> Result<Value, TotalsResetError> {
        // Python reads `shown.totals_path` and refuses before any file work.
        let path = match &self.totals_path {
            None => return Err(TotalsResetError::NoFile),
            Some(path) => path.clone(),
        };
        // Python moves the file aside BEFORE taking `status_lock` (handler.py:739).
        let previous =
            totals_reset_file(&path).map_err(|e| TotalsResetError::Io(e.to_string()))?;
        // Cloned off `self` so the guard borrows a local, as in [`Self::set_pricing`].
        let lock = Arc::clone(&self.status_lock);
        let _guard = lock.lock().unwrap();
        // Python's fresh `svc.totals`, the same dict `__init__` starts with.
        let mut fresh = Map::new();
        fresh.insert("prompt".to_string(), json!(0));
        fresh.insert("reused".to_string(), json!(0));
        fresh.insert("written".to_string(), json!(0));
        fresh.insert("prompt_ms".to_string(), json!(0.0));
        fresh.insert("decode_ms".to_string(), json!(0.0));
        self.totals = fresh;
        self.requests_done = 0;
        // Python's `svc.totals_since = time.time()`, as the service's own window start is.
        self.totals_since = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        self.save_totals();
        // Python's `str(prev) if prev else None`.
        Ok(json!({
            "status": "reset",
            "previous": previous.map(|path| path.to_string_lossy().into_owned()),
        }))
    }
}

/// Python's `ServicePrompt`'s template-kwargs half (the pure decision methods). The render pipeline
/// (`render_text`/`render_prompt`/`effort_tiers`) lands with the template field (p4-router-service).
impl<T: CoreTokenizer + ControlSource + DetokSource> ServiceCore<T> {
    /// Python's `ServicePrompt.thinking_on`: whether the reply may open a thinking block. A request's thinking
    /// off bans it, except on a template with its own `none` level (Inkling 2), where the level turns thinking
    /// down but the model still opens a short block. A forced tool call already prefilled with thinking off starts
    /// inside that call, not thinking.
    pub fn thinking_on(&self, kwargs: &Map<String, Value>, force: bool) -> bool {
        // Python's `kwargs.get("enable_thinking", True) is not False`: only the literal bool False bans thinking.
        let banned = matches!(kwargs.get("enable_thinking"), Some(Value::Bool(false)));
        if !banned {
            return true;
        }
        if force {
            return false;
        }
        self.dialect.none_effort()
    }

    /// Python's `ServicePrompt.minimal_off`: `minimal` as thinking off, for a template without that level.
    pub fn minimal_off(&self, kwargs: &Map<String, Value>) -> Map<String, Value> {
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

    /// Python's `ServicePrompt.thinking_kwargs`: the request's template kwargs, with the server's default effort
    /// when it names no effort and no thinking switch (a request's budget already named a level). An unknown
    /// server default is an `Err` (Python's `ValueError` from `effort_kwargs`).
    pub fn thinking_kwargs(&self, kwargs: &Map<String, Value>) -> Result<Map<String, Value>, String> {
        let kwargs = self.minimal_off(kwargs);
        if self.reasoning_effort.is_none()
            || kwargs.contains_key("reasoning_effort")
            || kwargs.contains_key("enable_thinking")
        {
            return Ok(kwargs);
        }
        let default = self.reasoning_effort.as_ref().unwrap();
        let mut out = kwargs;
        for (key, value) in effort_kwargs_to_map(&json!(default))? {
            out.insert(key, value);
        }
        Ok(out)
    }

    /// Python's `ServicePrompt.template_args`: the request's template kwargs as the model's template takes them —
    /// `minimal` as thinking off, the effort named as the dialect's own level, then the dialect's template kwargs.
    pub fn template_args(&self, kwargs: &Map<String, Value>) -> Result<Map<String, Value>, String> {
        let mut kwargs = self.minimal_off(kwargs);
        let effort = kwargs.get("reasoning_effort").cloned().unwrap_or(Value::Null);
        let names_an_effort = !(effort.is_null() || effort.as_str() == Some(""));
        if names_an_effort {
            let level = self.dialect.effort_level(&effort)?;
            kwargs.insert("reasoning_effort".into(), level);
        }
        Ok(self.dialect.template_kwargs(&kwargs))
    }
}

/// Python's `ServicePrompt`'s render pipeline: render and fit a prompt, and read the effort levels a model's
/// template supports. These need the model's template, set by [`ServiceCore::with_template`].
impl<T: CoreTokenizer + ControlSource + DetokSource> ServiceCore<T> {
    /// Attach the model's chat template (Python's `Service(template=...)`), and the server's effort-end switch.
    pub fn with_template(mut self, template: ChatTemplate, effort_end: bool) -> Self {
        self.template = Some(template);
        self.effort_end = effort_end;
        self
    }

    /// Attach the vision engine (Python's `Service(vision=...)`): the encoder that reads and encodes a
    /// request's images and videos. A server started with `--vision off` leaves it `None`, and a request
    /// carrying media is then refused (see [`ServiceCore::check_images`]).
    pub fn with_vision(mut self, vision: Arc<Mutex<Vision>>) -> Self {
        self.vision = Some(vision);
        self
    }

    /// Python's `ServicePrompt.render_prompt`: render the template. With `effort_end`, a non-default effort is
    /// rendered as the default up to the answer (same prefix, cache kept) and follows as a short system turn right
    /// before it.
    pub fn render_prompt(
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
            .as_ref()
            .ok_or_else(|| "a template is required to render a prompt".to_string())?;
        let messages_value = Value::Array(messages.to_vec());
        let render = |add_generation_prompt: bool, kw: &Map<String, Value>| -> Result<String, String> {
            template
                .render(&messages_value, tools, add_generation_prompt, kw)
                .map_err(|e| e.message)
        };
        if !self.effort_end || self.dialect.effort_turn().is_empty() || (!off && default_effort) {
            return render(true, &kwargs);
        }
        // Render the default up to the answer, then the effort turn, then the answer.
        let base: Map<String, Value> = kwargs
            .iter()
            .filter(|(key, _)| key.as_str() != "reasoning_effort" && key.as_str() != "enable_thinking")
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect();
        let history = render(false, &base)?;
        let full = render(true, &kwargs)?;
        let mine = render(false, &kwargs)?;
        if !full.starts_with(&mine) {
            // A template that cannot be split: render as asked.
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

    /// Python's `ServicePrompt.render_text`: (the prompt, the character spans where special-token text stays plain,
    /// the offsets where tokenizing starts afresh). A reply the request has begun follows the reply's header as
    /// plain text, tokenized afresh from its start.
    ///
    /// Deviation: Python's segmented-template path (`render_spans`) is left to a model's own encoder, which the
    /// shared [`ChatTemplate`] does not carry; the plain-text path is the one exercised here.
    pub fn render_text(
        &mut self,
        messages: &[Value],
        tools: Option<&Value>,
        kwargs: &Map<String, Value>,
    ) -> Result<(String, Vec<(usize, usize)>, Vec<usize>), String> {
        let thinking = self.thinking_on(kwargs, false);
        let (messages, lead) = continued_reply(messages, thinking);
        let literals = self.literals();
        let (marked, marked_tools, changed) = mark_think_literals(&messages, tools, &literals);
        let mut prompt = self.render_prompt(&marked, marked_tools.as_ref(), kwargs)?;
        let mut plain = if changed {
            let (unmarked, spans) = unmark_think_literals(&prompt, &literals);
            prompt = unmarked;
            spans
        } else {
            Vec::new()
        };
        let mut cuts: Vec<usize> = Vec::new();
        if lead.is_empty() {
            return Ok((prompt, plain, cuts));
        }
        // Python's lengths are character counts.
        let start = prompt.chars().count();
        prompt.push_str(&lead);
        plain.push((start, start + lead.chars().count()));
        if start != 0 {
            cuts.push(start);
        }
        Ok((prompt, plain, cuts))
    }

    /// Python's `ServicePrompt.encode_prompt`: the rendered, tokenized prompt (see [`ServiceCore::render_text`]).
    /// `videos`: the text standing for each video in prompt order, put in place of the template's marker before
    /// the prompt is tokenized, so its timestamps are tokenized with the text around them. `force`
    /// (frontend.forced_call): with thinking off, the forced call's opening ends the prompt, as a generation
    /// reads it.
    pub fn encode_prompt(
        &mut self,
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
        // Python's `if not plain and not cuts` takes the plain encode; empty spans make the two calls equivalent.
        let mut ids = self.tok.encode(&prompt, true, &plain, &cuts);
        // `force` with thinking off: the forced call's opening ends the prompt, after the no-think lead.
        if let Some(force) = force.filter(|f| !f.is_empty()) {
            if kwargs.get("enable_thinking").and_then(|v| v.as_bool()) == Some(false) {
                let lead = self.dialect.nothink_lead();
                ids.extend(self.tok.encode(&format!("{lead}{force}"), true, &[], &[]));
            }
        }
        Ok(ids)
    }
}
