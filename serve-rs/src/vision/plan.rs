#[allow(unused_imports)]
use super::*;

pub const GPU_MODES: [&str; 4] = ["peer", "split", "tensor", "pool"];
/// The legal `--vision` mode words.
pub const VISION_MODES: [&str; 3] = ["off", "dynamic", "cpu"];
/// The refusal text `vision_mode` gives for anything it cannot read.
pub const VISION_USAGE: &str =
    "vision: use one of off, dynamic, cpu or a GPU number, as nvidia-smi numbers them";

/// One card a `gpu` setting names: an `nvidia-smi` number, or a UUID where the environment gave one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GpuCard {
    /// An `nvidia-smi` number.
    Int(u64),
    /// A card identifier the environment supplied (a GPU UUID).
    Text(String),
}

impl std::fmt::Display for GpuCard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GpuCard::Int(n) => write!(f, "{n}"),
            GpuCard::Text(s) => write!(f, "{s}"),
        }
    }
}

/// Python `str()` of a config scalar, used where the engine would stringify a value.
pub(super) fn scalar_text(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        Value::Number(n) => n.to_string(),
        Value::Bool(b) => if *b { "true" } else { "false" }.to_string(),
        Value::Null => "null".to_string(),
        other => other.to_string(),
    }
}

/// Python `repr()` of a value, for the `vision_mode` refusal's "(got ...)" clause.
pub(super) fn py_repr_value(value: &Value) -> String {
    match value {
        Value::String(s) => format!("'{s}'"),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::Number(n) => n.to_string(),
        Value::Null => "None".to_string(),
        other => other.to_string(),
    }
}

/// Whether `text` is a non-empty run of ASCII digits — Python's `text.isascii() and text.isdigit()`. Odd
/// Unicode digits (٢, ²) are the error, not `int()`'s guess, exactly as `vision_mode` treats them.
pub(super) fn ascii_digits(text: &str) -> bool {
    !text.is_empty() && text.chars().all(|c| c.is_ascii_digit())
}

/// Python truthiness of a config value: `None`, `False`, `0`, `""`, `[]` and `{}` are false.
pub(super) fn py_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().map(|f| f != 0.0).unwrap_or(false),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// A gpu setting as the engine reads it: `""` (unset) or the text; a config may give a number or a list of
/// them. `gpu_text` in `vision.py`.
pub fn gpu_text(value: &Value) -> String {
    match value {
        Value::Null => String::new(),
        Value::Array(items) => items
            .iter()
            .map(|x| scalar_text(x).trim().to_string())
            .collect::<Vec<_>>()
            .join(","),
        other => scalar_text(other).trim().to_string(),
    }
}

/// `gpu_text` of a config key, `""` when the key is absent (Python's `cfg.get(key)` then `gpu_text`).
pub(super) fn gpu_cfg_text(cfg: &Value, key: &str) -> String {
    match cfg.get(key) {
        Some(value) => gpu_text(value),
        None => String::new(),
    }
}

/// The refusal for a `gpu` setting that is not a card number, a list of them, or `all`.
pub(super) fn gpu_card_error(text: &str) -> String {
    format!(
        "gpu \"{text}\": expected a card number like 0, a list like 0,1 (the first is the main card), \
         or all; see docs/configuration/gpus.md"
    )
}

/// `ValueError` with the engine's text unless `gpu`, `gpu-mode` and `gpu-share` read as settings. What needs
/// the cards (`all`) or the model is left to the engine's `--gpu-plan`. `check_gpu` in `vision.py`.
pub fn check_gpu(value: &Value, mode: &Value, share: &Value) -> Result<(), String> {
    let text = gpu_text(value);
    let mode_text = gpu_text(mode);
    let share_text = gpu_text(share);
    let mut cards: Option<usize> = None; // how many cards `gpu` names; None: not known without the engine
    if text.is_empty() {
        cards = Some(1);
    } else if text != "all" {
        let items: Vec<&str> = text.split(',').map(|x| x.trim()).collect();
        let all_digits = items.iter().all(|x| ascii_digits(x));
        if !all_digits {
            return Err(gpu_card_error(&text));
        }
        let numbers: Vec<u64> = items.iter().map(|x| x.parse::<u64>().unwrap_or(0)).collect();
        let unique: HashSet<u64> = numbers.iter().copied().collect();
        if unique.len() != items.len() {
            return Err(gpu_card_error(&text));
        }
        cards = Some(items.len());
    }
    if !mode_text.is_empty() && !GPU_MODES.contains(&mode_text.as_str()) {
        return Err(format!(
            "gpu-mode \"{mode_text}\": expected peer, split, tensor or pool; see docs/configuration/gpus.md"
        ));
    }
    let shown = if text.is_empty() { "0" } else { text.as_str() };
    if cards.is_some_and(|n| n > 1) && mode_text.is_empty() {
        let count = cards.unwrap();
        return Err(format!(
            "gpu {text} names {count} cards: set gpu-mode to peer, split or tensor; \
             see docs/configuration/gpus.md"
        ));
    }
    if cards == Some(1) && !mode_text.is_empty() {
        return Err(format!(
            "gpu-mode {mode_text}: gpu names one card (gpu \"{shown}\"); a mode needs two or more"
        ));
    }
    if cards == Some(1) && !share_text.is_empty() {
        return Err(format!(
            "gpu-share: gpu names one card (gpu \"{shown}\"); shares need two or more"
        ));
    }
    if mode_text == "pool" && !share_text.is_empty() {
        return Err(
            "gpu-share is unavailable with gpu-mode pool: each GPU runs a full replica".to_string()
        );
    }
    if !share_text.is_empty() {
        let items: Vec<&str> = share_text.split(',').map(|x| x.trim()).collect();
        // Python builds the whole list in a `try`; if ANY item fails to read, the list is empty.
        let numbers: Vec<f64> = items
            .iter()
            .map(|x| x.parse::<f64>().ok())
            .collect::<Option<Vec<f64>>>()
            .unwrap_or_default();
        let bad = numbers.is_empty()
            || !numbers.iter().all(|n| *n > 0.0 && *n != f64::INFINITY)
            || cards.is_some_and(|n| numbers.len() != n);
        if bad {
            let suffix = match cards {
                Some(n) => format!(" ({n} cards)"),
                None => String::new(),
            };
            return Err(format!(
                "gpu-share \"{share_text}\": expected one positive number per card of gpu{suffix}, like 3,1"
            ));
        }
    }
    Ok(())
}

/// The cards the engine runs on, main first, as `CUDA_VISIBLE_DEVICES` names them (`nvidia-smi` numbers, or a
/// UUID where the environment gave one); empty when none was chosen (the mock engine). `gpu_list` in
/// `vision.py`.
pub fn gpu_list(cfg: &Value) -> Vec<GpuCard> {
    let g = gpu_cfg_text(cfg, "gpu");
    if g.is_empty() || g == "all" {
        return Vec::new();
    }
    g.split(',')
        .map(|w| w.trim())
        .filter(|w| !w.is_empty())
        .map(|w| {
            if ascii_digits(w) {
                GpuCard::Int(w.parse::<u64>().unwrap_or(0))
            } else {
                GpuCard::Text(w.to_string())
            }
        })
        .collect()
}

/// The `nvidia-smi` numbers of the GPUs the engine uses, its main card first; `[0]` if none. `gpus_in_play`
/// in `vision.py`.
pub fn gpus_in_play(cfg: &Value) -> Vec<u64> {
    let smi: Vec<u64> = match cfg.get("gpu_smi") {
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(|i| match i {
                Value::Number(n) => n.as_u64(),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    };
    if !smi.is_empty() {
        return smi;
    }
    let numbered: Vec<u64> = gpu_list(cfg)
        .into_iter()
        .filter_map(|c| match c {
            GpuCard::Int(n) => Some(n),
            GpuCard::Text(_) => None,
        })
        .collect();
    if !numbered.is_empty() {
        numbered
    } else {
        vec![0]
    }
}

/// The engine arguments the model file carries. `engine_args` in `vision.py`.
pub fn engine_args(cfg: &Value) -> Vec<String> {
    match cfg.get("args") {
        Some(Value::Array(items)) => items.iter().map(scalar_text).collect(),
        _ => Vec::new(),
    }
}

/// The engine environment: only the `--gpu` cards are visible. `child_env` in `vision.py`. `base` stands in
/// for Python's `dict(os.environ)`; callers pass the real process environment.
pub fn child_env(cfg: &Value, base: &BTreeMap<String, String>) -> BTreeMap<String, String> {
    let mut env = base.clone();
    let cards = gpu_list(cfg);
    if !cards.is_empty() {
        // number cards as nvidia-smi does; CUDA's default order differs
        env.insert("CUDA_DEVICE_ORDER".to_string(), "PCI_BUS_ID".to_string());
        let devices: Vec<String> = cards.iter().map(|c| c.to_string()).collect();
        env.insert("CUDA_VISIBLE_DEVICES".to_string(), devices.join(","));
    }
    if let Some(share) = cfg.get("ram_table_share") {
        if py_truthy(share) {
            env.insert("BASALT_RAM_TABLE_SHARE".to_string(), scalar_text(share));
        }
    }
    env
}

/// The `--vision` setting: one of `VISION_MODES` (null: `"off"`) or a GPU number as a string (the sidecar's
/// own card); booleans and anything else are a `ValueError`. `vision_mode` in `vision.py`.
pub fn vision_mode(value: &Value) -> Result<String, String> {
    if value.is_null() {
        return Ok("off".to_string());
    }
    let text = scalar_text(value).trim().to_lowercase();
    if VISION_MODES.contains(&text.as_str()) {
        return Ok(text);
    }
    if ascii_digits(&text) {
        // odd Unicode digits are the error, not int()'s guess; "01" normalises to "1"
        return Ok(text.parse::<i64>().map(|n| n.to_string()).unwrap_or(text));
    }
    Err(format!("{VISION_USAGE} (got {})", py_repr_value(value)))
}

/// The GPU number a vision mode names (the sidecar's own card); `None` for off, dynamic and cpu.
/// `vision_card` in `vision.py`.
pub fn vision_card(mode: &Value) -> Option<u64> {
    let text = scalar_text(mode).trim().to_string();
    if ascii_digits(&text) {
        text.parse::<u64>().ok()
    } else {
        None
    }
}

/// The encoder process's environment: a GPU-numbered vision mode runs the sidecar on that card alone; the
/// other modes inherit the engine's environment. `vision_env` in `vision.py`.
pub fn vision_env(env: &BTreeMap<String, String>, mode: &Value) -> BTreeMap<String, String> {
    let mut out = env.clone();
    if let Some(card) = vision_card(mode) {
        out.insert("CUDA_DEVICE_ORDER".to_string(), "PCI_BUS_ID".to_string());
        out.insert("CUDA_VISIBLE_DEVICES".to_string(), card.to_string());
    }
    out
}

/// The startup item for image input: where the encoder runs; `None` when it is off. `vision_item` in
/// `vision.py`.
pub fn vision_item(vision: Option<&Value>, cfg: &Value) -> Option<String> {
    let vision = match vision {
        None => return None,
        Some(v) => v,
    };
    if !py_truthy(vision) {
        return None;
    }
    let mode = vision.get("mode");
    let cpu = Value::String("cpu".to_string());
    // `vision.get("mode") or "cpu"`
    let mode_or_cpu: &Value = match mode {
        Some(m) if py_truthy(m) => m,
        _ => &cpu,
    };
    if let Some(gpu) = vision_card(mode_or_cpu) {
        return Some(format!("vision=gpu{gpu}"));
    }
    let is_dynamic = matches!(mode, Some(m) if m == &Value::String("dynamic".to_string()));
    if is_dynamic {
        let listed = gpu_list(cfg);
        let first = listed.first().map(|c| c.to_string()).unwrap_or_else(|| "0".to_string());
        return Some(format!("vision=gpu{first}"));
    }
    Some("vision=cpu".to_string())
}

/// The engine's answer to one `--gpu-plan` (or `--help`) run: its exit code and its two streams as text — the
/// `subprocess.run(..., capture_output=True, text=True)` result `model_plan` and `flag_refused` read.
#[derive(Clone, Debug)]
pub struct PlanRun {
    /// The engine's exit code.
    pub returncode: i32,
    /// Its standard output.
    pub stdout: String,
    /// Its standard error.
    pub stderr: String,
}

/// Run the engine binary and capture its answer, as `subprocess.run(cmd, capture_output=True, text=True,
/// encoding="utf-8", errors="replace")`. The streams are read as lossy UTF-8, Python's `errors="replace"`.
pub fn real_plan_run(cmd: &[String]) -> Result<PlanRun, String> {
    let output = std::process::Command::new(cmd.first().ok_or("an empty command")?)
        .args(cmd.get(1..).unwrap_or(&[]))
        .output()
        .map_err(|e| e.to_string())?;
    Ok(PlanRun {
        returncode: output.status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&output.stdout).to_string(),
        stderr: String::from_utf8_lossy(&output.stderr).to_string(),
    })
}

/// The engine's choice for the `gpu`, `gpu-mode` and `gpu-share` settings (`basalt --gpu-plan`) for a model with its
/// flags: the cards, main first, as `"devices"` (their `CUDA_VISIBLE_DEVICES` spelling) and `"cards"`, the `"mode"` and
/// the `"shares"`, plus the lines to print once. The engine parses the flags by the model's own rules first and loads
/// nothing. `ValueError` (the `Err`) with the engine's reason.
///
/// DEVIATION: Python's `subprocess.run` seam is a module-level `mock.patch`; here the runner is an explicit `run`
/// parameter so the tests can answer without a process, and production passes [`real_plan_run`].
pub fn model_plan(
    run: &mut dyn FnMut(&[String]) -> Result<PlanRun, String>,
    engine_bin: &str,
    path: &str,
    value: &Value,
    words: &[String],
    mode: &Value,
    share: &Value,
) -> Result<Value, String> {
    let text = gpu_text(value);
    let mode_text = gpu_text(mode);
    let share_text = gpu_text(share);
    let mut cmd: Vec<String> =
        vec![engine_bin.to_string(), "--model".to_string(), path.to_string()];
    cmd.extend(words.iter().cloned());
    cmd.push("--gpu-plan".to_string());
    if !text.is_empty() {
        cmd.push("--gpu".to_string());
        cmd.push(text);
    }
    if !mode_text.is_empty() {
        cmd.push("--gpu-mode".to_string());
        cmd.push(mode_text);
    }
    if !share_text.is_empty() {
        cmd.push("--gpu-share".to_string());
        cmd.push(share_text);
    }
    let out = run(&cmd)
        .map_err(|_| format!("{engine_bin} could not check this model's flags"))?;
    // the engine's `error: ` lines, as its reason
    let errors: Vec<String> = out
        .stderr
        .lines()
        .filter(|ln| ln.contains("error: "))
        .filter_map(|ln| ln.split_once("error: ").map(|(_, rest)| rest.trim().to_string()))
        .collect();
    // the last line of the engine's output, as the plan; an empty or unreadable answer is no plan
    let plan: Value = out
        .stdout
        .trim()
        .lines()
        .last()
        .and_then(|ln| serde_json::from_str::<Value>(ln).ok())
        .unwrap_or_else(|| Value::Object(serde_json::Map::new()));
    if let Some(error) = plan.as_object().and_then(|o| o.get("error")) {
        if py_truthy(error) {
            return Err(scalar_text(error));
        }
    }
    if out.returncode != 0 || plan.as_object().is_none_or(serde_json::Map::is_empty) {
        let joined = errors.join("; ");
        return Err(if joined.is_empty() {
            format!(
                "{engine_bin} could not check this model's flags (exit code {})",
                out.returncode
            )
        } else {
            joined
        });
    }
    Ok(plan)
}

/// Whether the model refuses the flag. Trailing `--help` exits after parsing the group, before GPU planning. The
/// engine could not be run is not a refusal. `flag_refused` in `vision.py`; the `run` seam is as in [`model_plan`].
pub fn flag_refused(
    run: &mut dyn FnMut(&[String]) -> Result<PlanRun, String>,
    engine_bin: &str,
    path: &str,
    group: &[String],
) -> bool {
    let mut cmd: Vec<String> =
        vec![engine_bin.to_string(), "--model".to_string(), path.to_string(), "--gpu-plan".to_string()];
    cmd.extend(group.iter().cloned());
    cmd.push("--help".to_string());
    match run(&cmd) {
        // Python's `group[0]`; an empty group would raise there, so the empty flag names nothing.
        Ok(out) => out
            .stderr
            .contains(&format!("unknown argument: {}", group.first().map(String::as_str).unwrap_or(""))),
        Err(_) => false,
    }
}

/// Quote a path the sidecar's `ENC` or `ENCV` line would otherwise split: the sidecar reads `\` and `"`
/// escapes. `_enc_path` in `vision.py`.
pub fn enc_path(path: &str) -> Result<String, String> {
    if path.contains('\r') || path.contains('\n') || path.contains('\0') {
        return Err("encoder paths cannot contain CR, LF or NUL".to_string());
    }
    let needs_quote = path.chars().any(|c| c.is_whitespace() || c == '"');
    if !needs_quote {
        return Ok(path.to_string());
    }
    let mut out = String::with_capacity(path.len() + 2);
    out.push('"');
    for c in path.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            other => out.push(other),
        }
    }
    out.push('"');
    Ok(out)
}

// Reads of the encoder's pipe have a timeout: a read that never returns would hold the request turn for good.
// Generous: a cold model load or a slow encode is not a hang. A silent encoder is killed and the next request
// starts a fresh one.
