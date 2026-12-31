#[allow(unused_imports)]
use super::*;

// ---- the config file as text for the console ----

/// The per-process boot tag (`config_text.BOOT = os.urandom(4).hex()`): revisions of an earlier
/// run of the server are not this one's.
pub(super) static BOOT: OnceLock<String> = OnceLock::new();

pub(super) fn boot() -> &'static str {
    BOOT.get_or_init(|| {
        let mut bytes = [0u8; 4];
        getrandom::getrandom(&mut bytes).expect("random bytes for the config-text boot tag");
        bytes.iter().map(|byte| format!("{byte:02x}")).collect()
    })
}

/// (mtime ns, size, inode) of a file, as `os.stat` reports it; None when it cannot be stat'ed.
pub(super) type StatKey = (i64, u64, u64);

#[allow(dead_code)] // staged: the config editor's file-change detection calls this.
pub(super) fn stat_key(path: &Path) -> Option<StatKey> {
    let md = std::fs::metadata(path).ok()?;
    let nanos = md
        .modified()
        .ok()?
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as i64)
        .unwrap_or(0);
    #[cfg(unix)]
    let ino = md.ino();
    #[cfg(not(unix))]
    let ino = 0;
    Some((nanos, md.len(), ino))
}

/// The config file as text for the console's config editor (`config_text.ConfigText`).
pub struct ConfigText {
    /// The editor the page edits through.
    pub editor: ConfigEditor,
    /// What the file on disk sets, comments aside; None when it can't be read.
    pub(super) started: Option<Value>,
    /// What [`pending`] last read: (the file's stat, its answer).
    #[allow(dead_code)] // staged: `pending`'s stat cache rides the config editor's wiring.
    pub(super) seen: Option<(Option<StatKey>, bool)>,
    /// The `_settings` seam: what the file on disk sets now. The test replaces it the way it
    /// replaces the bound method.
    pub(crate) settings: Arc<dyn Fn() -> Option<Value> + Send + Sync>,
}

impl ConfigText {
    pub fn new(editor: ConfigEditor) -> Self {
        let settings: Arc<dyn Fn() -> Option<Value> + Send + Sync> = {
            let path = editor.path.clone();
            Arc::new(move || {
                let path = path.as_ref()?;
                read_config(&path.to_string_lossy(), None).ok()
            })
        };
        let started = settings();
        Self {
            editor,
            started,
            seen: None,
            settings,
        }
    }

    /// `pending` in `serve/config_text.py`: whether the file sets other things than the server
    /// started with, so a restart would change them. Asked with every state frame: the file is
    /// read only when its stat is another one.
    #[allow(dead_code)] // staged: the state frame that asks this rides the config editor's wiring.
    pub fn pending(&mut self) -> bool {
        if self.started.is_none() {
            return false;
        }
        let path = match self.editor.path.as_ref() {
            Some(p) => p.clone(),
            None => return false,
        };
        let now = stat_key(&path);
        if self.seen.as_ref().map_or(true, |(seen, _)| *seen != now) {
            let changed = (self.settings)() != self.started;
            self.seen = Some((now, changed));
        }
        self.seen.as_ref().map_or(false, |(_, changed)| *changed)
    }

    /// `_disk` in `serve/config_text.py`: (the file's text with plain line ends, as a page's field
    /// holds it, its revision for the page).
    pub(super) fn disk(&self) -> Result<(String, String), EditError> {
        let (text, revision) = self.editor.read()?;
        Ok((text.replace("\r\n", "\n"), format!("{revision}.{}", boot())))
    }

    pub(super) fn shown(text: &str, local: bool) -> String {
        if local {
            hide(text).0
        } else {
            hide(&bare(text)).0
        }
    }

    pub(super) fn to_text(text: &Value) -> Result<String, EditError> {
        match text {
            Value::String(s) => Ok(s.replace("\r\n", "\n")),
            _ => Err(EditError::Value("send {\"text\": TEXT}".to_string())),
        }
    }

    pub(super) fn editable(&self, local: bool) -> Result<(), EditError> {
        if !local || self.editor.path.is_none() {
            return Err(EditError::Value("this file can't be edited here".to_string()));
        }
        Ok(())
    }

    /// `read` in `serve/config_text.py`: the file for the page. `why` says what keeps it from
    /// being edited; only the revision when the page has this one.
    pub fn read(&self, revision: Option<&str>, local: bool) -> Result<Value, EditError> {
        let path = match self.editor.path.as_ref() {
            None => return Ok(json!({"why": "no-file"})),
            Some(p) => p.clone(),
        };
        let (text, now) = self.disk()?;
        let restart = self.started.is_some() && (self.settings)() != self.started;
        let mut out = json!({"revision": now, "restart": restart});
        if revision == Some(now.as_str()) {
            return Ok(out);
        }
        let why = if local && self.editor.writable() {
            ""
        } else if local {
            "read-only"
        } else {
            "remote"
        };
        out["file"] = json!(path.to_string_lossy());
        out["text"] = json!(Self::shown(&text, local));
        out["why"] = json!(why);
        out["keys"] = json!({
            "server": keys_for("server"),
            "engine": keys_for("engine"),
            "entry": keys_for("entry"),
        });
        Ok(out)
    }

    /// `_problems` in `serve/config_text.py`: [{line, message}] of a text, `line` 0 for the file
    /// as a whole, by the checks a start makes. Without `here` — a browser on this machine — also
    /// what it changes of `old` that only such a one may (`by_hand` names the key).
    pub(crate) fn problems(&self, text: &str, old: &str, here: bool) -> Vec<Value> {
        let blank = crate::config_json::without_comments(text);
        let raw: Value = match serde_json::from_str(&blank) {
            Ok(value) => value,
            Err(_) => {
                let (msg, pos) = json_error(&blank);
                // The reader stops at the next word: for a missing comma, the comma belongs before it.
                let comma = msg == "Expecting ',' delimiter";
                let at = if comma {
                    blank
                        .chars()
                        .take(pos)
                        .collect::<String>()
                        .trim_end()
                        .chars()
                        .count()
                        .saturating_sub(1)
                } else {
                    pos
                };
                let line = count_nl(text, at) + 1;
                return vec![json!({"line": line, "message": syntax_msg(&msg)})];
            }
        };
        let lines = if raw.is_object() { Some(Lines::new(text)) } else { None };
        let found_ps =
            problems(&self.editor.path_str(), self.editor.engine_bin.as_deref(), Some(text), &engine_flags_of_bin);
        let mut found: Vec<(Option<String>, String)> =
            found_ps.iter().map(|p| (p.path.clone(), p.message.clone())).collect();
        let strange: IndexMap<String, String> = match &lines {
            Some(l) => unknown(l),
            None => IndexMap::new(),
        };
        found.retain(|(p, _)| p.as_ref().map_or(true, |p| !strange.contains_key(p)));
        if found.is_empty() && strange.is_empty() {
            match model_settings(&build_parser(), &self.editor.cli, None, Some(text))
                .and_then(|settings| check_start(&settings).map(|()| settings))
            {
                Err(why) => found.push((None, why)),
                Ok(settings) => {
                    for (i, one) in settings.iter().enumerate() {
                        for message in model_file_problems(std::slice::from_ref(one)) {
                            // The message's words after the first ": ", cut before the file's note.
                            let after = message.split_once(": ").map_or(message.as_str(), |(_, rest)| rest);
                            let head = after.split_once(" (the \"model\"").map_or(after, |(head, _)| head);
                            found.push((Some(format!("models[{i}].model")), head.to_string()));
                        }
                    }
                }
            }
        }
        let mut out: Vec<Value> = Vec::new();
        let reported = found
            .into_iter()
            .chain(strange.into_iter().map(|(p, m)| (Some(p), m)));
        for (path, message) in reported {
            let line = match &lines {
                Some(l) => l.find(path.as_deref(), &message),
                None => 0,
            };
            let message = match &path {
                Some(p) if p.contains('.') => {
                    format!("{}: {message}", p.rsplit('.').next().unwrap_or(p.as_str()))
                }
                _ => message,
            };
            out.push(json!({"line": line, "message": message}));
        }
        if let Some(l) = &lines {
            for (i, key) in &l.twice {
                out.push(json!({"line": i, "message": format!("{key}: already set in this block")}));
            }
        }
        for (i, line) in text.split('\n').enumerate() {
            if line.contains(DOTS) {
                out.push(json!({"line": i + 1, "message": "a hidden value can't move to another key"}));
            }
        }
        if !here {
            let now = by_hand(text);
            let before = by_hand(old);
            let mut keys: BTreeSet<String> = BTreeSet::new();
            for (key, _, _) in counter_over(&now, &before).keys() {
                keys.insert(key.clone());
            }
            for (key, _, _) in counter_over(&before, &now).keys() {
                keys.insert(key.clone());
            }
            for key in keys {
                let line = match &lines {
                    Some(l) => l.find(None, &key),
                    None => 0,
                };
                out.push(json!({
                    "line": line,
                    "by_hand": key,
                    "message": format!("{key} can only be changed on the server's machine"),
                }));
            }
        }
        out.sort_by_key(|problem| problem["line"].as_u64().unwrap_or(0));
        out
    }

    /// `check` in `serve/config_text.py`: the problems of an edited text.
    pub fn check(&self, text: &Value, local: bool, here: bool) -> Result<Value, EditError> {
        self.editable(local)?;
        let (old, revision) = self.disk()?;
        let (_, values) = hide(&old);
        let unhid = unhide(&Self::to_text(text)?, &values);
        Ok(json!({"revision": revision, "problems": self.problems(&unhid, &old, here)}))
    }

    /// `merge` in `serve/config_text.py`: an edit made from `base`, put on the file as it is now
    /// (`base` in the answer), or the lines both changed (`rows`) until `picks`, "mine" or "file"
    /// for each in order, say which stay. `wait`: the edit can't be read as JSON yet. With
    /// `change`, one of Salty's (target, changes, remove), on the file as that would make it.
    pub fn merge(
        &self,
        base: &Value,
        text: &Value,
        picks: &Value,
        local: bool,
        change: Option<(Value, Value, bool)>,
    ) -> Result<Value, EditError> {
        self.editable(local)?;
        let base = Self::to_text(base)?;
        let mine = Self::to_text(text)?;
        let (old, revision) = self.disk()?;
        let disk = Self::shown(&old, true);
        if !reads(&mine) {
            return Ok(json!({"revision": revision, "wait": true}));
        }
        let mut theirs = disk.clone();
        if let Some((target, changes, remove)) = change {
            let got = self.preview(&target, &changes, remove, local)?;
            if got["revision"] != json!(revision) {
                return Err(EditError::Value("the config file is changing: try again".to_string()));
            }
            theirs = got["text"].as_str().expect("a preview has text").to_string();
        }
        let pick_list: Vec<bool> = match picks {
            Value::Array(items) => items.iter().map(|p| p.as_str() == Some("mine")).collect(),
            _ => Vec::new(),
        };
        let parts = merge(&base, &mine, &theirs);
        let (out, view) = settled(&parts, &pick_list);
        // The lines fit and the file does not: one version or the other.
        let (out, view) = if view.is_none() && !reads(&out) {
            let questions = parts.iter().filter(|p| p.marker() == "?").count();
            let left: Vec<bool> = if questions < pick_list.len() {
                pick_list[questions..].to_vec()
            } else {
                Vec::new()
            };
            let whole = vec![Part::Both(
                theirs.split('\n').map(str::to_string).collect(),
                mine.split('\n').map(str::to_string).collect(),
            )];
            settled(&whole, &left)
        } else {
            (out, view)
        };
        let mut result = json!({"revision": revision});
        match view {
            Some(view) => {
                result["rows"] = json!(view);
            }
            None => {
                result["base"] = json!(disk);
                result["text"] = json!(out);
            }
        }
        Ok(result)
    }

    /// `preview` in `serve/config_text.py`: the file's text with a change Salty proposes.
    pub fn preview(
        &self,
        target: &Value,
        changes: &Value,
        remove: bool,
        local: bool,
    ) -> Result<Value, EditError> {
        if self.editor.path.is_none() {
            return Err(EditError::Value("the server was started without a config file".to_string()));
        }
        let changes_opt = if changes.is_null() { None } else { Some(changes) };
        let (new, proposal) = {
            let _lock = self.editor.lock.lock().unwrap_or_else(|e| e.into_inner());
            self.editor.edit(target, changes_opt, remove, local)?
        };
        Ok(json!({
            "revision": format!("{}.{}", proposal["revision"].as_str().unwrap_or_default(), boot()),
            "text": Self::shown(&new.replace("\r\n", "\n"), local),
        }))
    }

    /// `save` in `serve/config_text.py`: write an edited text over the file `revision` names;
    /// Conflict when it is another one by now, ValueError for a text with problems. `here`: the
    /// browser is on this machine.
    pub fn save(&self, text: &Value, revision: &str, here: bool) -> Result<Value, EditError> {
        let text = Self::to_text(text)?;
        let _lock = self.editor.lock.lock().unwrap_or_else(|e| e.into_inner());
        let path = match self.editor.path.as_ref() {
            None => {
                return Err(EditError::Value(
                    "the server was started without a config file".to_string(),
                ))
            }
            Some(p) => p.clone(),
        };
        let (raw, now) = self.editor.read()?;
        if revision != format!("{now}.{}", boot()) {
            return Err(EditError::Conflict("the config file changed on disk".to_string()));
        }
        let old = raw.replace("\r\n", "\n");
        let (_, values) = hide(&old);
        let new = unhide(&text, &values);
        let found = self.problems(&new, &old, here);
        if let Some(first) = found.first() {
            let line = first["line"].as_u64().unwrap_or(0);
            let prefix = if line != 0 { format!("line {line}: ") } else { String::new() };
            return Err(EditError::Value(format!(
                "{prefix}{}",
                first["message"].as_str().unwrap_or_default()
            )));
        }
        let payload = if raw.contains("\r\n") {
            new.replace('\n', "\r\n")
        } else {
            new
        };
        self.editor.write(&payload, &now)?;
        Ok(json!({
            "status": "saved",
            "file": path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
            "backup": self.editor.backup().file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
        }))
    }
}

