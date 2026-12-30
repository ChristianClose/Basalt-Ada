#[allow(unused_imports)]
use super::*;

/// `config_edit.ConfigEditor`: the config file of a running server. `cli` is the command line it was
/// started with; `served` gives the names of its models and `cards` the machine's cards
/// (telemetry.machine_cards; empty: not known). Without a file a proposal is words for the command
/// line. The seams (`served`, `cards`, `engine_flags_of`, `probe_run`) exist for tests, the way the
/// Python tests mock them; `new` runs everything for real.
pub struct ConfigEditor {
    pub(crate) path: Option<PathBuf>,
    pub(crate) cli: Vec<String>,
    pub(crate) engine_bin: Option<String>,
    pub(super) served: Arc<dyn Fn() -> Vec<(String, String)> + Send + Sync>,
    pub(super) cards: Arc<dyn Fn() -> Vec<Value> + Send + Sync>,
    pub(super) engine_flags_of: Arc<dyn Fn(&str) -> Result<Option<HashSet<String>>, String> + Send + Sync>,
    pub(super) probe_run: Arc<dyn Fn(&[String]) -> Result<PlanRun, String> + Send + Sync>,
    pub(crate) lock: Mutex<()>,
    pub(super) written: Mutex<Option<String>>,
}

impl ConfigEditor {
    pub fn new(path: Option<&str>, cli: Vec<String>, engine_bin: Option<&str>) -> Self {
        Self::with_seams(path, cli, engine_bin, None, None, None, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_seams(
        path: Option<&str>,
        cli: Vec<String>,
        engine_bin: Option<&str>,
        served: Option<Arc<dyn Fn() -> Vec<(String, String)> + Send + Sync>>,
        cards: Option<Arc<dyn Fn() -> Vec<Value> + Send + Sync>>,
        engine_flags_of: Option<Arc<dyn Fn(&str) -> Result<Option<HashSet<String>>, String> + Send + Sync>>,
        probe_run: Option<Arc<dyn Fn(&[String]) -> Result<PlanRun, String> + Send + Sync>>,
    ) -> Self {
        Self {
            path: path.map(|p| abs_path(Path::new(p))),
            cli,
            engine_bin: engine_bin.map(|s| s.to_string()),
            served: served.unwrap_or_else(|| Arc::new(|| -> Vec<(String, String)> { Vec::new() })),
            cards: cards.unwrap_or_else(|| Arc::new(|| -> Vec<Value> { Vec::new() })),
            engine_flags_of: engine_flags_of.unwrap_or_else(|| Arc::new(engine_flags_of_bin)),
            probe_run: probe_run.unwrap_or_else(|| Arc::new(command_probe)),
            lock: Mutex::new(()),
            written: Mutex::new(None),
        }
    }

    /// Where a save keeps the file it replaces: basalt_config.prev.json, beside the file itself.
    pub fn backup(&self) -> PathBuf {
        let real = self.real_path();
        let stem = real
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        real.with_file_name(format!("{stem}.prev.json"))
    }

    /// The file a save changes: through a symlink, the file it points at.
    pub(super) fn real_path(&self) -> PathBuf {
        let path = self.path.clone().unwrap_or_default();
        std::fs::canonicalize(&path).unwrap_or(path)
    }

    pub(crate) fn path_str(&self) -> String {
        self.path
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default()
    }

    /// (text without a byte order mark, revision) of the file on disk. `_read`.
    pub(crate) fn read(&self) -> Result<(String, String), EditError> {
        let path = self
            .path
            .clone()
            .ok_or_else(|| EditError::Value("the config file can't be read: no path".to_string()))?;
        let data = std::fs::read(&path).map_err(|e| EditError::Value(format!("the config file can't be read: {e}")))?;
        let body: &[u8] = if data.starts_with(&BOM) {
            &data[BOM.len()..]
        } else {
            &data
        };
        let text =
            std::str::from_utf8(body).map_err(|e| EditError::Value(format!("the config file can't be read: {e}")))?;
        Ok((text.to_string(), sha256_hex(&data)))
    }

    /// `started` (settings_view) with the packs the config does not name yet, and the file on disk
    /// where it is no longer the one the server started with. `view`.
    pub fn view(&self, started: &Value) -> Value {
        let mut out = match started.as_object() {
            Some(map) => map.clone(),
            None => Map::new(),
        };
        let cards = (self.cards)();
        if !cards.is_empty() {
            out.insert("cards".to_string(), Value::Array(cards));
        }
        if self.path.is_some() {
            let raw = match read_config(&self.path_str(), None) {
                Ok(raw) => raw,
                Err(_) => return Value::Object(out),
            };
            let now = without_secrets(&raw);
            let running = out.get("config").cloned().unwrap_or(Value::Null);
            if !canon_eq(&now, &running) {
                out.insert("config_on_disk".to_string(), now);
            }
            let models: Vec<Value> = raw
                .get("models")
                .and_then(|v| v.as_array())
                .cloned()
                .unwrap_or_default();
            out.insert(
                "packs".to_string(),
                Value::Array(self.packs(&models).into_iter().map(Value::String).collect()),
            );
        }
        Value::Object(out)
    }

    /// The model files in the folders the config's entries name that no entry uses; of one in parts,
    /// its first. `packs`.
    pub fn packs(&self, models: &[Value]) -> Vec<String> {
        let here = config_dir(&self.path_str());
        let mut used: Vec<PathBuf> = Vec::new();
        for m in models {
            if let Some(model) = m.get("model").and_then(|v| v.as_str()) {
                used.push(abs_path(&here.join(expanduser(model))));
            }
        }
        let mut folders: Vec<PathBuf> = Vec::new();
        for u in &used {
            if let Some(parent) = u.parent() {
                if !folders.contains(&parent.to_path_buf()) {
                    folders.push(parent.to_path_buf());
                }
            }
        }
        folders.sort();
        let mut out: Vec<String> = Vec::new();
        for folder in &folders {
            let names = match std::fs::read_dir(folder) {
                Ok(entries) => {
                    let mut names: Vec<String> = entries
                        .flatten()
                        .map(|e| e.file_name().to_string_lossy().into_owned())
                        .collect();
                    names.sort();
                    names
                }
                Err(_) => continue,
            };
            for name in names {
                let candidate = folder.join(&name);
                if name.ends_with(".basalt") && !used.contains(&candidate) && !is_later_part(&name) {
                    out.push(candidate.to_string_lossy().into_owned());
                }
            }
        }
        out.truncate(MAX_PACKS);
        out
    }

    /// Whether this server may save: the file and its folder writable. `writable`.
    pub fn writable(&self) -> bool {
        let real = self.real_path();
        real.is_file()
            && file_access(&real, W_OK)
            && real.parent().map(|p| file_access(p, W_OK)).unwrap_or(false)
    }

    /// ValueError for a file the next start would refuse, by the start's own checks and with this
    /// command line. `files`: also whether the model files are there. `_check_start`.
    pub(super) fn check_start(&self, text: &str, files: bool) -> Result<(), EditError> {
        let found = problems(
            &self.path_str(),
            self.engine_bin.as_deref(),
            Some(text),
            &*self.engine_flags_of,
        );
        if let Some(first) = found.first() {
            let prefix = match &first.path {
                Some(p) if !p.is_empty() => format!("{p}: "),
                _ => String::new(),
            };
            return Err(EditError::Value(format!("{prefix}{}", first.message)));
        }
        let parsed =
            model_settings(&build_parser(), &self.cli, None, Some(text)).map_err(EditError::Value)?;
        self.checked(&parsed, files)
    }

    /// `_checked`: the start's checks, and with `files` whether the model files are there.
    pub(super) fn checked(&self, settings: &[Parsed], files: bool) -> Result<(), EditError> {
        check_start(settings).map_err(EditError::Value)?;
        if files {
            let missing = model_file_problems(settings);
            if let Some(first) = missing.first() {
                return Err(EditError::Value(first.clone()));
            }
        }
        Ok(())
    }

    /// ValueError for a card this machine does not have, where the server knows its cards.
    /// `_check_cards`.
    pub(super) fn check_cards(&self, changes: &[(String, Value)]) -> Result<(), EditError> {
        let cards = (self.cards)();
        if cards.is_empty() {
            return Ok(());
        }
        for key in ["gpu", "vision"] {
            if key == "vision" && std::env::var("CUDA_VISIBLE_DEVICES").is_ok() {
                continue; // nvidia-smi's own numbers, not places in that list
            }
            let value = changes
                .iter()
                .find(|(k, _)| k == key)
                .map(|(_, v)| v)
                .unwrap_or(&Value::Null);
            let asked: Vec<u64> = gpu_text(value)
                .split(',')
                .map(str::trim)
                .filter(|x| !x.is_empty() && x.is_ascii() && x.bytes().all(|b| b.is_ascii_digit()))
                .filter_map(|x| x.parse().ok())
                .collect();
            let missing: Vec<u64> = asked
                .iter()
                .copied()
                .filter(|n| !cards.iter().any(|c| c.get("index").and_then(|v| v.as_u64()) == Some(*n)))
                .collect();
            if missing.is_empty() {
                continue;
            }
            let have: Vec<String> = cards
                .iter()
                .map(|c| {
                    let index = c.get("index").map(py_str_of).unwrap_or_default();
                    let name = c.get("name").and_then(|v| v.as_str()).unwrap_or_default();
                    let gib = c.get("gib");
                    let gib_part = match gib {
                        Some(v) if py_truthy(v) => format!(", {} GiB)", py_str_of(v)),
                        _ => ")".to_string(),
                    };
                    format!("{index} ({name}{gib_part}")
                })
                .collect();
            let missing_text: Vec<String> = missing.iter().map(|n| n.to_string()).collect();
            return Err(EditError::Value(format!(
                "{key}: this machine has no card {}. Its cards: {}",
                missing_text.join(", "),
                have.join(", ")
            )));
        }
        Ok(())
    }

    /// The bytes of a model's file, or of all its parts when it names the first of several.
    /// `_pack_size`.
    pub(super) fn pack_size(&self, given: &str) -> Option<u64> {
        let path = config_dir(&self.path_str()).join(expanduser(given));
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let parts: Vec<PathBuf> = if name.ends_with("-01.basalt") {
            let prefix = &name[..name.len() - "01.basalt".len()];
            let parent = path.parent()?;
            let entries = std::fs::read_dir(parent).ok()?;
            entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.file_name()
                        .map(|n| {
                            let n = n.to_string_lossy();
                            n.len() == prefix.len() + 9
                                && n.starts_with(prefix)
                                && &n[n.len() - 7..] == ".basalt"
                                && n[prefix.len()..n.len() - 7].bytes().all(|b| b.is_ascii_digit())
                        })
                        .unwrap_or(false)
                })
                .collect()
        } else {
            vec![path]
        };
        let mut total: u64 = 0;
        for p in &parts {
            total += p.metadata().ok()?.len();
        }
        if total == 0 {
            None
        } else {
            Some(total)
        }
    }

    /// The path of a pack named by its file name alone, where only one of packs() has it; else what
    /// was given. `_model_path`.
    pub(super) fn model_path(&self, given: &str, models: &[Value]) -> String {
        if config_dir(&self.path_str()).join(expanduser(given)).exists() {
            return given.to_string();
        }
        let want = given.to_lowercase();
        let found: Vec<String> = self
            .packs(models)
            .into_iter()
            .filter(|p| {
                let path = Path::new(p);
                let base = path
                    .file_name()
                    .map(|n| n.to_string_lossy().to_lowercase())
                    .unwrap_or_default();
                let stem = path
                    .file_stem()
                    .map(|n| n.to_string_lossy().to_lowercase())
                    .unwrap_or_default();
                want == base || want == stem
            })
            .collect();
        if found.len() == 1 {
            found.into_iter().next().unwrap()
        } else {
            given.to_string()
        }
    }

    /// What keeps a change from taking effect: a command-line flag wins over the file, an entry over
    /// "engine". `_notes`.
    pub(super) fn notes(&self, at: &Target, changes: &[(String, Value)], models: &[Value]) -> Vec<Value> {
        let typed: HashSet<String> = self
            .cli
            .iter()
            .filter(|w| w.starts_with("--"))
            .map(|w| {
                let head = w.split('=').next().unwrap_or(w);
                let bare = head.strip_prefix("--").unwrap_or(head);
                bare.strip_prefix("no-").unwrap_or(bare).to_string()
            })
            .collect();
        let mut out: Vec<Value> = Vec::new();
        for (key, _) in changes {
            if typed.contains(key) {
                out.push(json!({"kind": "command-line", "key": key}));
            }
        }
        if let Target::Block(name) = at {
            if name == "engine" {
                for (key, _) in changes {
                    let names: Vec<String> = models
                        .iter()
                        .filter(|m| {
                            m.as_object()
                                .map(|o| o.keys().any(|k| config_name(k) == *key))
                                .unwrap_or(false)
                        })
                        .map(entry_name)
                        .collect();
                    if !names.is_empty() {
                        out.push(json!({"kind": "own", "key": key, "names": names}));
                    }
                }
            }
        }
        out
    }

    /// A flag its model does not have stops an entry's start: ask the engine, which reads the file's
    /// header only. `_check_model`.
    pub(super) fn check_model(&self, at: usize, text: &str, changes: &[(String, Value)]) -> Result<(), EditError> {
        let engine_bin = match &self.engine_bin {
            Some(b) => b,
            None => return Ok(()),
        };
        let parsed = model_settings(&build_parser(), &self.cli, None, Some(text)).map_err(EditError::Value)?;
        let path = parsed
            .get(at)
            .and_then(|p| p.args.get("model"))
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_string();
        let server_flags = server_flag_names();
        for (key, value) in changes {
            if value.is_null() || server_flags.contains(key) {
                continue;
            }
            let words = engine_words(key, value, None).map_err(EditError::Value)?;
            if !words.is_empty() {
                let probe = self.probe_run.clone();
                let mut run = move |cmd: &[String]| -> Result<PlanRun, String> { probe(cmd) };
                if flag_refused(&mut run, engine_bin, &path, &words) {
                    return Err(EditError::Value(format!("this model has no setting {key}")));
                }
            }
        }
        Ok(())
    }
}
