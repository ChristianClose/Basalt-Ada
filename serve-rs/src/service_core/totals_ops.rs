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
        self.prepare_ref(&[]).thinking_on(kwargs, force)
    }

    pub fn minimal_off(&self, kwargs: &Map<String, Value>) -> Map<String, Value> {
        self.prepare_ref(&[]).minimal_off(kwargs)
    }

    pub fn thinking_kwargs(&self, kwargs: &Map<String, Value>) -> Result<Map<String, Value>, String> {
        self.prepare_ref(&[]).thinking_kwargs(kwargs)
    }

    pub fn template_args(&self, kwargs: &Map<String, Value>) -> Result<Map<String, Value>, String> {
        self.prepare_ref(&[]).template_args(kwargs)
    }
}

impl<T: CoreTokenizer + ControlSource + DetokSource> ServiceCore<T> {
    pub fn with_template(mut self, template: ChatTemplate, effort_end: bool) -> Self {
        self.template = Some(template);
        self.effort_end = effort_end;
        self
    }

    pub fn with_vision(mut self, vision: Arc<Mutex<Vision>>) -> Self {
        self.vision = Some(vision);
        self
    }

    pub fn render_prompt(
        &self,
        messages: &[Value],
        tools: Option<&Value>,
        kwargs: &Map<String, Value>,
    ) -> Result<String, String> {
        self.prepare_ref(&[]).render_prompt(messages, tools, kwargs)
    }

    pub fn render_text(
        &mut self,
        messages: &[Value],
        tools: Option<&Value>,
        kwargs: &Map<String, Value>,
    ) -> Result<(String, Vec<(usize, usize)>, Vec<usize>), String> {
        let literals = self.literals();
        self.prepare_ref(&literals).render_text(messages, tools, kwargs)
    }

    pub fn encode_prompt(
        &mut self,
        messages: &[Value],
        tools: Option<&Value>,
        kwargs: &Map<String, Value>,
        videos: Option<&[String]>,
        force: Option<&str>,
    ) -> Result<Vec<u32>, String> {
        let literals = self.literals();
        self.prepare_ref(&literals)
            .encode_prompt(messages, tools, kwargs, videos, force)
    }
}
