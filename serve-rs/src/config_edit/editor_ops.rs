#[allow(unused_imports)]
use super::*;

impl ConfigEditor {
    /// (the file's new text, the proposal) of a change against the file on disk. Without `files` no
    /// path of the change is looked at, so a caller who may not save learns nothing about this
    /// machine's disk. `_edit`.
    pub(crate) fn edit(
        &self,
        target: &Value,
        changes: Option<&Value>,
        remove: bool,
        files: bool,
    ) -> Result<(String, Value), EditError> {
        let (text, revision) = self.read()?;
        let raw = read_config(&self.path_str(), Some(&text)).map_err(EditError::Value)?;
        let models: Vec<Value> = match raw.get("models") {
            Some(Value::Array(items)) if items.iter().all(|m| m.is_object()) => items.clone(),
            _ => return Err(EditError::Value("the config file's models is not a list of entries".to_string())),
        };
        let at = find_target(target, &models, &(self.served)()).map_err(EditError::Value)?;
        let block: String = match &at {
            Target::Block(name) => name.clone(),
            _ => "entry".to_string(),
        };
        let old: Value = match &at {
            Target::New => json!({}),
            Target::Index(i) => models.get(*i).cloned().unwrap_or_else(|| json!({})),
            Target::Block(name) => raw.get(name).cloned().unwrap_or_else(|| json!({})),
        };
        if !old.is_object() {
            return Err(EditError::Value(format!(
                "the config file's {} is not an object",
                at_shown(&at)
            )));
        }
        // Python's dict comprehension: a later spelling of a key replaces the value, keeping the
        // first position.
        let mut have: Map<String, Value> = Map::new();
        if let Some(entries) = old.as_object() {
            for (k, v) in entries {
                have.insert(config_name(k), v.clone());
            }
        }

        let (want, new) = if remove {
            if let Some(c) = changes {
                if py_truthy(c) {
                    return Err(EditError::Value(
                        "send remove: true without changes, which removes the whole entry; to remove one key give it null"
                            .to_string(),
                    ));
                }
            }
            let removable = match &at {
                Target::New => false,
                Target::Index(_) => true,
                Target::Block(name) => raw.as_object().is_some_and(|o| o.contains_key(name)),
            };
            if !removable {
                return Err(EditError::Value("there is nothing to remove".to_string()));
            }
            if let Target::Index(_) = &at {
                if models.len() == 1 {
                    return Err(EditError::Value(
                        "this is the only model, and the server does not start without one: add another first"
                            .to_string(),
                    ));
                }
            }
            let kept: Vec<String> = have.keys().filter(|k| BY_HAND.contains(*k)).cloned().collect();
            if !kept.is_empty() && !matches!(at, Target::Index(_)) {
                return Err(EditError::Value(by_hand_text(&kept)));
            }
            let want: Vec<(String, Value)> =
                have.iter().map(|(k, _)| (k.clone(), Value::Null)).collect();
            (want, remove_block(&text, &at))
        } else {
            let mut want =
                checked_changes(&block, changes.unwrap_or(&Value::Null)).map_err(EditError::Value)?;
            if matches!(at, Target::New) {
                let has_model = want.iter().any(|(k, v)| k == "model" && py_truthy(v));
                if !has_model {
                    return Err(EditError::Value(
                        "a new entry needs \"model\", the path of its .basalt file (live_state lists the packs on disk)"
                            .to_string(),
                    ));
                }
            }
            if files {
                let resolved = want
                    .iter()
                    .find(|(k, _)| k == "model")
                    .and_then(|(_, v)| v.as_str())
                    .map(|m| self.model_path(m, &models));
                if let Some(resolved) = resolved {
                    if let Some(slot) = want.iter_mut().find(|(k, _)| k == "model") {
                        slot.1 = Value::String(resolved);
                    }
                }
            }
            // Keys the file already says so, with the same type and value, drop out.
            want.retain(|(k, v)| {
                if v.is_null() {
                    return have.contains_key(k);
                }
                match have.get(k) {
                    None => true,
                    Some(previous) => py_type_tag(previous) != py_type_tag(v) || !canon_eq(previous, v),
                }
            });
            if want.is_empty() {
                return Err(EditError::Value(
                    "nothing to change: the config file already says so. If the server doesn't show it yet, it needs a restart"
                        .to_string(),
                ));
            }
            if matches!(at, Target::New) {
                // model first, alias second, the rest in the order they came (a stable sort).
                want.sort_by_key(|(k, _)| match k.as_str() {
                    "model" => 0,
                    "alias" => 1,
                    _ => 2,
                });
            }
            let new = edit_text(&text, &at, &want);
            (want, new)
        };

        if files {
            self.check_cards(&want)?;
        }
        match self.check_start(&new, files) {
            Ok(()) => {}
            Err(failed) => {
                if let Err(before) = self.check_start(&text, files) {
                    if before.to_string() == failed.to_string() {
                        return Err(EditError::Value(format!(
                            "the config file already has an error, which has to be fixed first: {before}"
                        )));
                    }
                }
                return Err(EditError::Value(format!("the server would not start with this change: {failed}")));
            }
        }
        if files && !remove && matches!(at, Target::New | Target::Index(_)) {
            let at_index = match &at {
                Target::New => models.len(),
                Target::Index(i) => *i,
                Target::Block(_) => 0,
            };
            self.check_model(at_index, &new, &want)?;
        }

        let want_value: Value = Value::Object(want.iter().cloned().collect());
        let op = if remove {
            "remove"
        } else if matches!(at, Target::New) {
            "add"
        } else {
            "set"
        };
        let name = if block == "entry" {
            entry_name(if matches!(at, Target::New) { &want_value } else { &old })
        } else {
            block.clone()
        };
        let mut proposal = json!({
            "target": at_shown(&at),
            "block": block,
            "op": op,
            "file": self.path.as_ref().and_then(|p| p.file_name()).map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
            "name": name,
            "revision": revision,
            "changes": want.iter().map(|(k, v)| json!({"key": k, "from": have.get(k).cloned().unwrap_or(Value::Null), "to": v})).collect::<Vec<Value>>(),
            "notes": if remove { Vec::new() } else { self.notes(&at, &want, &models) },
        });
        if files {
            if let Some(model) = want
                .iter()
                .find(|(k, _)| k == "model")
                .and_then(|(_, v)| v.as_str())
                .filter(|m| !m.is_empty())
            {
                if let Some(size) = self.pack_size(model) {
                    // Python's round(size / 2**30, 1).
                    let gib: f64 = format!("{:.1}", size as f64 / (1024.0 * 1024.0 * 1024.0))
                        .parse()
                        .unwrap_or(0.0);
                    proposal.as_object_mut().unwrap().insert(
                        "pack".to_string(),
                        json!({"gib": gib, "cards": (self.cards)()}),
                    );
                }
            }
        }
        Ok((new, proposal))
    }

    /// What a change would do, with nothing written: its `changes` with the values they replace, and
    /// as `revision` the file they were made from. For a change that can't be saved here `paste`
    /// says why and `add` is the text to add by hand. `local`: this caller may save. `propose`.
    pub fn propose(
        &self,
        target: &Value,
        changes: Option<&Value>,
        local: bool,
        remove: bool,
    ) -> Result<Value, EditError> {
        if self.path.is_none() {
            return self.words(target, changes, remove, local);
        }
        let mut proposal = self.edit(target, changes, remove, local)?.1;
        let why = if local && self.writable() {
            ""
        } else if local {
            "read-only"
        } else {
            "remote"
        };
        if !why.is_empty() {
            let obj = proposal.as_object_mut().unwrap();
            obj.remove("revision");
            let new: Vec<(String, Value)> = obj
                .get("changes")
                .and_then(|v| v.as_array())
                .map(|items| {
                    items
                        .iter()
                        .filter_map(|c| {
                            let key = c.get("key")?.as_str()?.to_string();
                            let to = c.get("to")?;
                            if to.is_null() {
                                None
                            } else {
                                Some((key, to.clone()))
                            }
                        })
                        .collect()
                })
                .unwrap_or_default();
            let op = obj.get("op").and_then(|v| v.as_str()).unwrap_or_default();
            let add = if op == "add" {
                entry_lines(&new)
            } else {
                new.iter()
                    .map(|(k, v)| member(k, v))
                    .collect::<Vec<_>>()
                    .join(",\n")
            };
            obj.insert("paste".to_string(), Value::String(why.to_string()));
            obj.insert("add".to_string(), Value::String(add));
        }
        Ok(proposal)
    }

    /// A proposal for a server started without a file: the flags to add to its command line.
    /// `_words`.
    pub(super) fn words(
        &self,
        target: &Value,
        changes: Option<&Value>,
        remove: bool,
        files: bool,
    ) -> Result<Value, EditError> {
        let server = target.as_str() == Some("server");
        if remove || target.as_str() == Some("new") {
            return Err(EditError::Value(
                "the server was started without a config file, with one model on its command line".to_string(),
            ));
        }
        let want =
            checked_changes(if server { "server" } else { "entry" }, changes.unwrap_or(&Value::Null))
                .map_err(EditError::Value)?;
        if want.iter().any(|(_, v)| v.is_null()) {
            return Err(EditError::Value(
                "the server was started without a config file, so there is no key to remove: tell the user which flag to leave out of the command line"
                    .to_string(),
            ));
        }
        let parser = build_parser();
        let known = server_options(&parser);
        let cwd = std::env::current_dir().map_err(|e| EditError::Value(e.to_string()))?;
        let server_flags = server_flag_names();
        let mut words: Vec<String> = Vec::new();
        for (key, value) in &want {
            if server_flags.contains(key) {
                let act = *known
                    .get(key)
                    .ok_or_else(|| EditError::Value(format!("{key}: not a server option")))?;
                words.extend(option_words("command line", key, value, act, &cwd).map_err(EditError::Value)?);
            } else {
                let flag = engine_words(key, value, None).map_err(EditError::Value)?;
                check_engine_values(&flag, "command line").map_err(EditError::Value)?;
                words.extend(flag);
            }
        }
        if files {
            self.check_cards(&want)?;
        }
        let cli: Vec<String> = self.cli.iter().cloned().chain(words.iter().cloned()).collect();
        let parsed = model_settings(&parser, &cli, None, None).map_err(EditError::Value)?;
        self.checked(&parsed, files)?;
        Ok(json!({
            "target": if server { "server" } else { "engine" },
            "block": "command-line",
            "op": "set",
            "name": "",
            "file": "",
            "notes": [],
            "changes": want.iter().map(|(k, v)| json!({"key": k, "from": null, "to": v})).collect::<Vec<Value>>(),
            "paste": "no-file",
            "add": posix_join(&words),
        }))
    }

    /// Put `new` in the place of the file `revision` names, which is kept as `backup`; the caller
    /// holds `lock`. `write`.
    pub fn write(&self, new: &str, revision: &str) -> Result<(), EditError> {
        let real = self.real_path();
        let like = std::fs::metadata(&real)
            .map_err(|e| EditError::Io(format!("the config file can't be read: {e}")))?;
        let old =
            std::fs::read(&real).map_err(|e| EditError::Io(format!("the config file can't be read: {e}")))?;
        if sha256_hex(&old) != revision {
            return Err(EditError::Conflict("the config file changed since this was proposed".to_string()));
        }
        let mut data: Vec<u8> = if old.starts_with(&BOM) { BOM.to_vec() } else { Vec::new() };
        data.extend_from_slice(new.as_bytes());
        let backup = self.backup();
        let mut written = self.written.lock().unwrap_or_else(|e| e.into_inner());
        if written.as_deref() != Some(revision) || !backup.exists() {
            put(&backup, &old, &like).map_err(|e| EditError::Io(e.to_string()))?;
        }
        put(&real, &data, &like).map_err(|e| EditError::Io(e.to_string()))?;
        *written = Some(sha256_hex(&data));
        Ok(())
    }

    /// Make a proposed change in the file. Conflict when the file is not the one `revision` names.
    /// The file it replaces is kept as `backup`, unless that is this server's own last save: the
    /// backup stays the version from before Salty's changes. `save`.
    pub fn save(
        &self,
        target: &Value,
        changes: Option<&Value>,
        revision: &str,
        remove: bool,
    ) -> Result<Value, EditError> {
        let _lock = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        if self.path.is_none() {
            return Err(EditError::Value("the server was started without a config file".to_string()));
        }
        if revision != self.read()?.1 {
            return Err(EditError::Conflict("the config file changed since this was proposed".to_string()));
        }
        let (new, proposal) = self.edit(target, changes, remove, true)?;
        if proposal.get("revision").and_then(|v| v.as_str()) != Some(revision) {
            return Err(EditError::Conflict("the config file changed since this was proposed".to_string()));
        }
        self.write(&new, revision)?;
        Ok(json!({
            "status": "saved",
            "file": proposal.get("file").cloned().unwrap_or(Value::Null),
            "changes": proposal.get("changes").cloned().unwrap_or(Value::Null),
            "backup": self.backup().file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
        }))
    }
}

