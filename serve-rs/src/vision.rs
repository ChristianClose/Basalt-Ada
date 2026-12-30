//! Port of `serve/engine/vision.py` — the GPU / vision-mode / card logic and, later, the `Vision` and
//! `EngineVision` sidecar engines.
//!
//! This first phase ports the **pure** settings logic: how the `gpu`, `gpu-mode` and `gpu-share` and `--vision`
//! config settings read, validate and name cards, and how the child processes' environments are pinned. Every
//! function here is a faithful copy of its Python counterpart, including the exact error wording; the
//! `ValueError` texts are reproduced character for character because tests and operators read them.
//!
//! The engine-dependent half — the `Vision` sidecar (subprocess, workdir, image encoding, caching, eviction),
//! the `EngineVision` subclass, and `model_plan` / `flag_refused` / `gpu_card_name` (which shell out to the
//! engine binary or `nvidia-smi`) — lands in a later phase, together with `MediaFile.supply`'s wiring.

#![allow(dead_code)] // TODO(p3-vision): the engine-dependent half is not ported yet.

use serde_json::Value;
use std::collections::{BTreeMap, HashSet};

use crate::media_file::{Media, RawKeys, ReadMedia, Rows, VideoRows};
use crate::image_source::ImageSources;
use crate::media_file::{MediaFile, MediaManifest};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// The legal `gpu-mode` settings.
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
fn scalar_text(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        Value::Number(n) => n.to_string(),
        Value::Bool(b) => if *b { "true" } else { "false" }.to_string(),
        Value::Null => "null".to_string(),
        other => other.to_string(),
    }
}

/// Python `repr()` of a value, for the `vision_mode` refusal's "(got ...)" clause.
fn py_repr_value(value: &Value) -> String {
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
fn ascii_digits(text: &str) -> bool {
    !text.is_empty() && text.chars().all(|c| c.is_ascii_digit())
}

/// Python truthiness of a config value: `None`, `False`, `0`, `""`, `[]` and `{}` are false.
fn py_truthy(value: &Value) -> bool {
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
fn gpu_cfg_text(cfg: &Value, key: &str) -> String {
    match cfg.get(key) {
        Some(value) => gpu_text(value),
        None => String::new(),
    }
}

/// The refusal for a `gpu` setting that is not a card number, a list of them, or `all`.
fn gpu_card_error(text: &str) -> String {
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
/// How long the sidecar may take to answer `READY` on start.
pub const VISION_READY_S: f64 = 300.0;
/// How long the sidecar may take to answer one `ENC`/`ENCV` line.
pub const VISION_ENCODE_S: f64 = 300.0;
/// Room for about 64 images: the byte budget the encoded-image cache evicts against.
pub const VISION_CACHE_BYTES: usize = 1 << 30;
/// Matches the decoder's `kMaxImagePixels`: an image past this is refused before its pixels are loaded.
pub const IMAGE_MAX_PIXELS: usize = 64 << 20;
/// One request's images, as the encoder will get them.
pub const IMAGE_REQUEST_BYTES: usize = 1 << 30;
/// All requests' read images waiting for their turn to encode.
pub const IMAGE_WAITING_BYTES: usize = 2 << 30;
/// One request's videos, as read.
pub const VIDEO_REQUEST_BYTES: usize = 1 << 30;
/// One video's merged tokens over all its groups (`--video-max-tokens`).
pub const VIDEO_MAX_TOKENS: usize = 8192;
/// What the decoder reads for a client: formats whose header gives the size that decoding will produce, and whose
/// cost is in proportion. Out: EPS (runs Ghostscript), ICO, JPEG 2000.
pub const PILLOW_FORMATS: [&str; 11] = [
    "JPEG", "PNG", "BMP", "GIF", "WEBP", "TIFF", "AVIF", "HEIF", "TGA", "PPM", "QOI",
];

/// Python `hashlib.sha256(data).hexdigest()`.
fn sha256_hex(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    let mut out = String::with_capacity(64);
    for b in hasher.finalize() {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

/// Python `hashlib.sha256(data).hexdigest()[:32]`: the cache key a request's bytes are known by.
fn cache_key(data: &[u8]) -> String {
    sha256_hex(data)[..32].to_string()
}

/// One request media to encode: its kind (`"image"` or `"video"`), its bytes, and a video's sampling options.
pub type Job = (String, Vec<u8>, Option<BTreeMap<String, Value>>);

/// What `_combine` hands back for a request's media: the engine-side embeddings file, the memory cache's concatenated
/// publish bytes on disk, or the in-engine manifest that names the engine's own media handles.
pub enum Combined {
    /// The engine-side manifest: the embeddings file plus what `supply` would re-supply.
    File(MediaFile),
    /// The concatenated publish bytes on disk (the memory cache's request file).
    Path(PathBuf),
    /// The in-engine manifest: opaque handles with a verified-byte fallback.
    Manifest(MediaManifest),
}

impl Combined {
    /// The path the engine reads the request's embeddings from.
    pub fn path(&self) -> &Path {
        match self {
            Combined::File(mf) => &mf.path,
            Combined::Path(p) => p,
            Combined::Manifest(mm) => &mm.path,
        }
    }
}

/// `Vision.normalize` with Pillow absent: the formats the decoder reads itself pass through, and anything else is
/// refused with the message `_converted` raises when its import fails. The EXIF turn and the conversion to PNG land
/// with the image-decode crate (phase 2d); until then a JPEG passes as it came, exactly as it does without Pillow.
fn default_normalize(data: &[u8]) -> Result<Vec<u8>, String> {
    let jpeg = data.starts_with(&[0xff, 0xd8, 0xff]);
    let png = data.starts_with(&[0x89, b'P', b'N', b'G', b'\r', b'\n', 0x1a, b'\n']);
    let bmp = data.starts_with(b"BM");
    let gif = data.starts_with(b"GIF87a") || data.starts_with(b"GIF89a");
    if jpeg || png || bmp || gif {
        return Ok(data.to_vec());
    }
    Err("this image format needs Pillow (`uv sync` in the Basalt folder); JPEG, PNG, BMP and GIF work without it"
        .to_string())
}

/// The token count and `fit` canvas Python's `debug.hit(media)` reads off a media: an image's token count, or a
/// video's total rows — the same product `_remember` charges a video's bytes.
fn media_tokens(media: &Media) -> (i64, Option<(i64, i64)>) {
    match &media.rows {
        Rows::Image(tokens) => (*tokens, media.fit),
        Rows::Video(video) => (video.groups * video.rows, media.fit),
    }
}

/// A media as the debug batch record sees it: its token count and fit canvas.
fn media_hit(media: &Media) -> crate::vision_debug::MediaHit {
    let (tokens, fit) = media_tokens(media);
    crate::vision_debug::MediaHit { tokens, fit }
}

/// The batch's named media as debug hits, by image place.
fn media_hits(named: &HashMap<usize, Media>) -> HashMap<usize, crate::vision_debug::MediaHit> {
    named.iter().map(|(i, m)| (*i, media_hit(m))).collect()
}

/// The batch's carried media as debug hits, by cache key.
fn media_hits_of(results: &HashMap<String, Media>) -> HashMap<String, crate::vision_debug::MediaHit> {
    results.iter().map(|(k, m)| (k.clone(), media_hit(m))).collect()
}

/// The engine batch's answer: each image place's media — the one sent by name, else the one the cache carries. The
/// engine path's `answer()` in `EngineVision._encode_pinned`.
fn batch_answer(
    keys: &[Option<String>],
    named: &HashMap<usize, Media>,
    results: &HashMap<String, Media>,
) -> Result<Vec<Media>, String> {
    keys.iter()
        .enumerate()
        .map(|(i, k)| {
            if let Some(m) = named.get(&i) {
                return Ok(m.clone());
            }
            match k {
                Some(k) => results
                    .get(k)
                    .cloned()
                    .ok_or_else(|| format!("an encoded image vanished from the batch: {k}")),
                None => Err("an image place has no cache key".to_string()),
            }
        })
        .collect()
}

/// Python `str()` of a config value, for the video encoder's words: a string bare, a number as it reads, and a float
/// keeping the trailing `.0` Python's repr gives a whole number.
fn py_str_value(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::Number(n) => {
            if n.is_f64() {
                let text = format!("{}", n.as_f64().unwrap_or(0.0));
                if text.contains('.') || text.contains('e') || text.contains('E') {
                    text
                } else {
                    format!("{text}.0")
                }
            } else {
                n.to_string()
            }
        }
        Value::Null => "None".to_string(),
        other => other.to_string(),
    }
}

/// A video's sampling options as the encoder's words: `k=v` sorted by key, a float by its repr and the rest by `str`
/// — the same text for every value Python's `repr` and `str` agree on, and the bare text for a string.
fn video_words(opts: &BTreeMap<String, Value>) -> String {
    opts.iter()
        .map(|(k, v)| format!("{k}={}", py_str_value(v)))
        .collect::<Vec<_>>()
        .join(" ")
}

/// One published answer in the cache: where its bytes live, how many tokens they are, how many bytes that is, and the
/// digest taken when it was published so a later read can prove the file has not been swapped.
#[derive(Clone)]
struct CacheEntry {
    path: PathBuf,
    tokens: i64,
    bytes: usize,
    digest: String,
}

/// The engine's own encoder, for `--vision dynamic` (`EngineVision` in `vision.py`): the batch image encode and the
/// video encode run over the engine's pipe, `registers_media` is the engine's `info["media_cache"] == 1`, and
/// `video_state` is its video capability read from the start lines. The sidecar's encoder is the `enc`/`encv` seams
/// instead; a `Vision` is one or the other, never both.
pub trait VisionEngine {
    /// One batch ENC over the engine's pipe: encode each (image, part) job and hand back the engine's `OK ...` line
    /// per job, in order. `register` is whether the engine should retain the images as media handles.
    fn encode_images(&mut self, jobs: &[(PathBuf, PathBuf)], register: bool) -> Result<Vec<String>, String>;
    /// One ENCV over the engine's pipe: the engine borrows its slots once for the video's groups.
    fn encode_video(&mut self, video: &Path, out: &Path, words: &str) -> Result<String, String>;
    /// Whether the engine registers media handles, its `info["media_cache"] == 1`.
    fn registers_media(&self) -> bool {
        false
    }
    /// Whether the engine's encoder reads video, from its start lines; None before the engine has run.
    fn video_state(&self) -> Option<String> {
        None
    }
}

/// The resident encoder's cache and its work folder — the stateful heart of `Vision` in `vision.py`. The encoded-image
/// cache is keyed by content hash and bounded by bytes; a pin holds an entry against eviction for as long as a request
/// is using it. The engine-coupled half — the sidecar subprocess, the Pillow normalization and the encode
/// orchestration that fills this cache — lands in a later phase; this is the cache, the pins, the eviction and the
/// verified reads, ported faithfully and tested without a sidecar.
///
/// The Python class guards this state with a `threading.Lock` whose scope is fine-grained (some methods lock
/// themselves, others expect the caller to hold the lock). The exclusive-access equivalent here is `&mut self`; the
/// lock's exact scope and the concurrent-request tests come with the encode orchestration.
pub struct Vision {
    /// The encoder's scratch directory: images in, embeddings out, shared with the encoder process by path.
    pub dir: PathBuf,
    workdir_closed: bool,
    /// The encoded-image cache, in insertion order; eviction drops the least-recently-used that is not pinned.
    cache: Vec<(String, CacheEntry)>,
    /// Each image's key to the number of requests using it; an entry with a pin survives eviction.
    pinned: HashMap<String, usize>,
    /// The bytes the cache holds, against `cache_limit`.
    pub cache_bytes: usize,
    /// The byte budget; the Python tests patch `VISION_CACHE_BYTES`, so it is a field here.
    pub cache_limit: usize,
    /// A cached video's groups, beside its cache entry.
    videos: HashMap<String, VideoRows>,
    /// Raw image digests mapped to their normalized cache keys, bounded.
    pub raw_keys: RawKeys,
    /// The immutable publish bytes a memory cache retains under the same eviction budget.
    verified_blobs: HashMap<String, Vec<u8>>,
    /// Engine-owned media handles for the in-engine manifest path; shared with the manifest's invalidate closure.
    media_handles: Arc<Mutex<HashMap<String, String>>>,
    /// The `fit` canvas an encoder used, keyed, so a cache hit still reports the size.
    fits: HashMap<String, (i64, i64)>,
    /// The media the engine has read, by key: their rows are neither encoded nor read from the cache nor written again.
    pub seen: ReadMedia,
    /// Whether the verified publish bytes are retained in memory (the `media_cache` setting).
    pub media_cache: bool,
    /// `--vision dynamic`: the encoder runs inside the engine process (`EngineVision`); its manifest names the
    /// engine's own media handles. False for the sidecar.
    pub in_engine: bool,
    /// The engine's encoder, set by `attach` for `--vision dynamic`; None for the sidecar, whose encoder is the
    /// `enc`/`encv` seams. `EngineVision.engine` in `vision.py`.
    pub engine: Option<Box<dyn VisionEngine>>,
    /// One ENC round trip: write the answer to `out`, hand back the encoder's line. Python monkey-patches `v._enc`;
    /// this is that seam, and the default is the "no sidecar running" shape — an empty line, i.e. "the vision encoder
    /// stopped". The real sidecar round trip replaces it (p3-vision-engine phase 2d).
    pub enc: Box<dyn FnMut(&Path, &Path) -> Result<String, String>>,
    /// One ENCV round trip, the same seam for a video.
    pub encv: Box<dyn FnMut(&Path, &Path, &str) -> Result<String, String>>,
    /// The image normalizer. Python patches `v.normalize`; the default is Python's `normalize` with Pillow absent.
    pub normalize: Box<dyn FnMut(&[u8]) -> Result<Vec<u8>, String>>,
    /// `vision.load_image`: one source's bytes under the request's policy. Python patches it at module level; the
    /// default reads under the policy with the image kind.
    pub load_image: Box<dyn FnMut(&str, Option<&ImageSources>) -> Result<Vec<u8>, String>>,
    /// `vision.read_video`: one video source's bytes under the request's policy. Python patches it at module level;
    /// the default reads under the policy with the video kind (decoding is the encoder's).
    pub load_video: Box<dyn FnMut(&str, Option<&ImageSources>) -> Result<Vec<u8>, String>>,
    /// The `basalt-vision` encoder subprocess for `--vision cpu` or a GPU number, installed by
    /// `install_sidecar`; None for `--vision dynamic` (the engine encodes over its own pipe) and for the
    /// tests' fakes. The encoder's `READY`/`VIDEO`/`ENC`/`ENCV` life lives in the `Sidecar` behind it.
    pub sidecar: Option<Arc<Mutex<Sidecar>>>,
}

/// `Vision` is `Send + Sync` by force. Its encoder seams (`enc`/`encv`/`normalize`/`load_image`) and its engine
/// are `Box<dyn FnMut>` / `Box<dyn VisionEngine>`, which are not `Send` on their own, so an auto derivation
/// would leave `Vision` `!Send` and a `ServiceCore` carrying it could not cross the router's threads. A service
/// only ever touches its vision under one lock, one request at a time: the whole vision migrates between
/// threads as one, and the non-atomic state inside (the seams' captured data, the cache) is never raced. The
/// seams a running server installs own `Send` data.
unsafe impl Send for Vision {}
unsafe impl Sync for Vision {}

impl Vision {
    /// A cache and its own fresh work folder, as `Vision.__init__` sets them up (minus the sidecar and the log).
    pub fn new(media_cache: bool) -> Self {
        Vision {
            dir: vision_dir(),
            workdir_closed: false,
            cache: Vec::new(),
            pinned: HashMap::new(),
            cache_bytes: 0,
            cache_limit: VISION_CACHE_BYTES,
            videos: HashMap::new(),
            raw_keys: RawKeys::new(),
            verified_blobs: HashMap::new(),
            media_handles: Arc::new(Mutex::new(HashMap::new())),
            fits: HashMap::new(),
            seen: ReadMedia::new(),
            media_cache,
            in_engine: false,
            engine: None,
            enc: Box::new(|_img, _out| Ok(String::new())),
            encv: Box::new(|_vid, _out, _words| Ok(String::new())),
            normalize: Box::new(default_normalize),
            load_image: Box::new(|source, allowed| {
                crate::image_source::load_image(source, allowed, &crate::image_source::IMAGE)
                    .map_err(|e| e.message().to_string())
            }),
            load_video: Box::new(|source, allowed| {
                crate::image_source::load_image(source, allowed, &crate::image_source::VIDEO)
                    .map_err(|e| e.message().to_string())
            }),
            sidecar: None,
        }
    }

    /// The in-engine encoder (`EngineVision.__init__` in `vision.py`): `--vision dynamic`, so the encoder runs inside
    /// the engine process and the work folder is gated on the engine's image label. The engine itself is attached
    /// later (`attach`); until then the engine paths refuse with "the engine is not attached".
    pub fn engine(media_cache: bool) -> Self {
        let mut v = Vision::new(media_cache);
        v.in_engine = true;
        v
    }

    /// Attach the engine (`--vision dynamic`): its media handles and read-media notes belonged to the engine that is
    /// gone, so they are discarded; the verified bytes stay, a cache hit still serves them. `EngineVision.attach`.
    pub fn attach(&mut self, engine: Box<dyn VisionEngine>) {
        self.media_handles.lock().unwrap().clear();
        self.seen.clear();
        self.engine = Some(engine);
    }

    /// Whether the encoder reads video, from its start lines; None before it has said. The engine's own
    /// capability for `--vision dynamic` (`EngineVision.video_state`); the sidecar's `VIDEO` line otherwise.
    pub fn video_state(&self) -> Option<String> {
        if let Some(engine) = self.engine.as_ref() {
            return engine.video_state();
        }
        self.sidecar
            .as_ref()
            .and_then(|s| s.lock().ok().and_then(|guard| guard.video_state()))
    }

    /// Whether the encoder is running. The engine's life is the engine's business (`EngineVision.alive`); the
    /// sidecar's is its process, which is down once it has stopped or exited.
    pub fn alive(&self) -> bool {
        match self.sidecar.as_ref() {
            Some(sidecar) => sidecar.lock().map(|mut s| s.alive()).unwrap_or(false),
            None => true,
        }
    }

    /// Stop the encoder; encoded images stay cached on disk. `EngineVision.unload` for the engine, `Vision.unload`
    /// for the sidecar.
    pub fn unload(&mut self) {
        if let Some(sidecar) = self.sidecar.as_ref() {
            if let Ok(mut s) = sidecar.lock() {
                s.unload();
            }
        }
    }

    /// Start the encoder again, keeping the cache. `EngineVision.restart` for the engine, `Vision.restart` for the
    /// sidecar.
    pub fn restart(&mut self) {
        if let Some(sidecar) = self.sidecar.as_ref() {
            if let Ok(mut s) = sidecar.lock() {
                let _ = s.restart();
            }
        }
    }

    /// Install the `basalt-vision` sidecar (`--vision cpu` or a GPU number): start it and point the `enc`/`encv`
    /// seams at it, so the encode path's round trips go over its pipe. The engine (`--vision dynamic`) encodes over
    /// its own pipe instead and never carries a sidecar.
    pub fn install_sidecar(&mut self, spawn: SpawnSpec) -> Result<(), String> {
        let mut sidecar = Sidecar::new(spawn);
        sidecar.start()?;
        self.attach_sidecar(sidecar);
        Ok(())
    }

    /// Point the `enc`/`encv` seams at an already-started `sidecar`, and keep a handle for the life methods.
    fn attach_sidecar(&mut self, sidecar: Sidecar) {
        let sidecar = Arc::new(Mutex::new(sidecar));
        let enc_sidecar = Arc::clone(&sidecar);
        self.enc = Box::new(move |img, out| {
            enc_sidecar
                .lock()
                .map(|mut s| s.enc(img, out))
                .unwrap_or_else(|_| Ok(String::new()))
        });
        let encv_sidecar = Arc::clone(&sidecar);
        self.encv = Box::new(move |vid, out, words| {
            encv_sidecar
                .lock()
                .map(|mut s| s.encv(vid, out, words))
                .unwrap_or_else(|_| Ok(String::new()))
        });
        self.sidecar = Some(sidecar);
    }

    /// Shutdown: the encoder quits, and the work folder goes with the embeddings cached in it. `Vision.close`.
    pub fn close(&mut self) {
        if let Some(sidecar) = self.sidecar.as_ref() {
            if let Ok(mut s) = sidecar.lock() {
                s.quit();
            }
        }
        self.close_workdir();
    }

    /// The work folder, recreated if it has gone (the encoder's Windows integrity label only matters on Windows, so
    /// the ordinary private folder is all this needs here). `_ensure_workdir` in `vision.py`.
    pub fn ensure_workdir(&mut self) -> Result<PathBuf, String> {
        if self.workdir_closed {
            return Err("the vision encoder has shut down".to_string());
        }
        if !self.dir.is_dir() {
            self.dir = vision_dir();
        }
        Ok(self.dir.clone())
    }

    /// Shutdown: the work folder goes with the embeddings cached in it. `_close_workdir` in `vision.py`.
    pub fn close_workdir(&mut self) {
        self.workdir_closed = true;
        self.verified_blobs.clear();
        let _ = std::fs::remove_dir_all(&self.dir);
    }

    /// Note `key` as in use by one more request, and mark its cache entry most-recent. `_pin` in `vision.py`.
    pub fn pin(&mut self, key: &str, pins: &mut Vec<String>) {
        *self.pinned.entry(key.to_string()).or_insert(0) += 1;
        pins.push(key.to_string());
        if let Some(pos) = self.cache.iter().position(|(k, _)| k == key) {
            let entry = self.cache.remove(pos);
            self.cache.push(entry);
        }
    }

    /// Release each pinned key and evict whatever the budget allows. `_unpin` in `vision.py`.
    pub fn unpin(&mut self, pins: &[String]) {
        for key in pins {
            if let Some(count) = self.pinned.get_mut(key.as_str()) {
                *count -= 1;
                if *count == 0 {
                    self.pinned.remove(key);
                }
            }
        }
        self.evict();
    }

    /// Drop the least-recently-used entries that no request pins, until the cache is within its byte budget. `_evict`.
    pub fn evict(&mut self) {
        let unpinned: Vec<String> = self
            .cache
            .iter()
            .map(|(k, _)| k.clone())
            .filter(|k| !self.pinned.contains_key(k))
            .collect();
        for key in unpinned {
            if self.cache_bytes <= self.cache_limit {
                break;
            }
            self.forget(&key);
        }
    }

    /// Drop a cache entry and its file on eviction or failed verification. The caller's pin is left in place, so the
    /// image is re-encoded rather than left missing under a request that is already using it. `_forget` in `vision.py`.
    pub fn forget(&mut self, key: &str) {
        self.media_handles.lock().unwrap().remove(key);
        self.verified_blobs.remove(key);
        self.fits.remove(key);
        if let Some(pos) = self.cache.iter().position(|(k, _)| k == key) {
            let entry = self.cache.remove(pos).1;
            let _ = std::fs::remove_file(&entry.path); // quietly: the encoder may still hold it (Windows)
            self.cache_bytes = self.cache_bytes.saturating_sub(entry.bytes);
            self.videos.remove(key);
        }
    }

    /// Publish an encoder's answer: read and digest its bytes ONCE, and hand them back, so the request that published
    /// them sends the very bytes it verified rather than trusting a later read of a Low-writable file. `_remember`.
    pub fn remember(
        &mut self,
        key: &str,
        out: &Path,
        tokens: i64,
        fit: Option<(i64, i64)>,
    ) -> std::io::Result<(Vec<u8>, i64)> {
        let blob = std::fs::read(out)?;
        let digest = sha256_hex(&blob);
        let entry = CacheEntry {
            path: out.to_path_buf(),
            tokens,
            bytes: blob.len(),
            digest,
        };
        // An update keeps its place in the order; a new entry is appended (most-recent).
        match self.cache.iter().position(|(k, _)| k == key) {
            Some(pos) => self.cache[pos].1 = entry,
            None => self.cache.push((key.to_string(), entry)),
        }
        if let Some(fit) = fit {
            self.fits.insert(key.to_string(), fit);
        }
        self.cache_bytes += blob.len();
        if self.media_cache {
            self.verified_blobs.insert(key.to_string(), blob.clone());
        }
        self.evict();
        Ok((blob, tokens))
    }

    /// A cache hit as the verified bytes the request will send, or `None` to fall through to a re-encode. With a
    /// memory cache the immutable publish bytes stand in; otherwise the file is read ONCE and its digest checked
    /// against the one taken at publish, so a same-user process that swaps the cached file cannot change what the
    /// model receives. `_read_verified` in `vision.py`.
    pub fn read_verified(&mut self, key: &str) -> Option<Vec<u8>> {
        let (path, digest) = match self.cache.iter().find(|(k, _)| k == key) {
            Some((_, entry)) => (entry.path.clone(), entry.digest.clone()),
            None => return None,
        };
        if self.media_cache {
            if let Some(blob) = self.verified_blobs.get(key) {
                return Some(blob.clone());
            }
        }
        let blob = match std::fs::read(&path) {
            Ok(blob) => blob,
            Err(_) => {
                self.forget(key);
                return None;
            }
        };
        if sha256_hex(&blob) != digest {
            self.forget(key);
            return None;
        }
        Some(blob)
    }

    /// A cached picture or video with its bytes. Encoded again it keeps the name the engine has read it under.
    /// `_carried` in `vision.py`.
    pub fn carried(&self, key: &str, blob: Vec<u8>) -> Option<Media> {
        let found = self.cache.iter().find(|(k, _)| k == key)?;
        let (digest, tokens) = (found.1.digest.clone(), found.1.tokens);
        let name = self.seen.get(key).map(|m| m.name).unwrap_or(digest);
        let rows = match self.videos.get(key) {
            Some(video) => Rows::Video(video.clone()),
            None => Rows::Image(tokens),
        };
        Some(Media {
            key: key.to_string(),
            name,
            rows,
            blob: Some(blob),
            fit: self.fits.get(key).copied(),
        })
    }

    /// A picture or video whose name can stand for it in the request; `None` when its bytes have to go with it.
    /// `_named` in `vision.py`.
    pub fn named(&self, key: &str, needed: bool) -> Option<Media> {
        if needed || self.media_cache {
            return None;
        }
        self.seen.get(key)
    }

    /// The keys still cached, least-recently-first. (Test/inspection helper mirroring the Python dict's order.)
    pub fn cached_keys(&self) -> Vec<String> {
        self.cache.iter().map(|(k, _)| k.clone()).collect()
    }

    /// Whether `key` still has a cache entry. Python's `nkey in cache`.
    fn cache_has(&self, key: &str) -> bool {
        self.cache.iter().any(|(k, _)| k == key)
    }

    /// The request's images, read under its policy and normalized, each source once. Called outside the request
    /// turn, so a slow source holds up only its own request. `read` in `vision.py`.
    pub fn read(
        &mut self,
        sources: &[String],
        allowed: Option<&ImageSources>,
    ) -> Result<Vec<Vec<u8>>, String> {
        let mut seen: HashMap<String, Vec<u8>> = HashMap::new();
        let mut out: Vec<Vec<u8>> = Vec::with_capacity(sources.len());
        let mut total = 0usize;
        for source in sources {
            // Python's `isinstance(source, str)` guard always holds here: every request source is a string, and a
            // repeated source is read once.
            if !seen.contains_key(source.as_str()) {
                let raw = (self.load_image)(source.as_str(), allowed)?;
                let rkey = cache_key(&raw);
                let nkey = self.raw_keys.get(&rkey).map(str::to_string);
                let hit = match &nkey {
                    Some(nk) => self.cache_has(nk) || self.named(nk, false).is_some(),
                    None => false,
                };
                let data = if hit {
                    raw
                } else {
                    let data = (self.normalize)(&raw)?;
                    // Python's `data is not raw` identity check: a pass-through normalize returns the same object,
                    // so the raw-to-normalized map moves only when the bytes actually changed; content equality is
                    // that check's Rust form.
                    if data != raw {
                        let nk = cache_key(&data);
                        self.raw_keys.set(rkey.clone(), nk);
                        self.raw_keys.trim();
                    }
                    data
                };
                total += data.len();
                if total > IMAGE_REQUEST_BYTES {
                    return Err(format!(
                        "the request's images are larger than {} MiB",
                        IMAGE_REQUEST_BYTES >> 20
                    ));
                }
                seen.insert(source.clone(), data.clone());
            }
            let data = seen.get(source.as_str()).expect("the source was just read").clone();
            out.push(data.clone());
            crate::vision_debug::push_data(data);
        }
        Ok(out)
    }

    /// A video's bytes, read under the request's policy (VIDEO_MAX_BYTES at most). Decoding is the encoder's.
    /// `read_video` in `vision.py`.
    pub fn read_video(&mut self, source: &str, allowed: Option<&ImageSources>) -> Result<Vec<u8>, String> {
        (self.load_video)(source, allowed)
    }

    /// Encode a request's images (from read) into one embeddings file; return it and each image's token count.
    pub fn encode(&mut self, images: &[Vec<u8>]) -> Result<(Combined, Vec<Rows>), String> {
        let jobs: Vec<Job> = images
            .iter()
            .map(|data| ("image".to_string(), data.clone(), None))
            .collect();
        self.encode_media(&jobs)
    }

    /// Encode a request's images and videos — (kind, bytes, video options) in prompt order — into one embeddings
    /// file; return it and, per item, an image's token count or a video's VideoRows. `encode_media` in `vision.py`.
    pub fn encode_media(&mut self, jobs: &[Job]) -> Result<(Combined, Vec<Rows>), String> {
        let mut pins: Vec<String> = Vec::new();
        let gathered = self.gather(jobs, &mut pins, None);
        let result = match gathered {
            Ok(media) => match self.combine(jobs, &media) {
                Ok(combined) => {
                    let rows: Vec<Rows> = media.iter().map(|m| m.rows.clone()).collect();
                    Ok((combined, rows))
                }
                Err(e) => Err(e),
            },
            Err(e) => Err(e),
        };
        self.unpin(&pins); // the finally: the request is done with them whatever happened
        result
    }

    /// Put the rows `error` (the engine's refusal) asks for in the file; False when it asks for none this file lacks.
    /// `MediaFile.supply` in `media_file.py`: the engine dropped a request's conversation, so the media it still needs
    /// is gathered again — re-encoded or carried — and the file rewritten whole.
    pub fn supply(
        &mut self,
        mf: &mut MediaFile,
        jobs: &[Job],
        error: &str,
    ) -> Result<bool, String> {
        let need = match mf.places_to_supply(error) {
            None => return Ok(false),
            Some(need) => need,
        };
        let fresh = need.iter().filter(|i| !mf.with_rows.contains(i)).count();
        println!(
            "[server] media={} read again: {} (their conversation is gone)",
            jobs.len(),
            fresh
        );
        // An image whose bytes are still as they came has to be normalized: its key says so, and the bounded map may
        // have dropped it since.
        for ((kind, data, _), m) in jobs.iter().zip(mf.media.iter()) {
            if kind == "image" {
                let raw = cache_key(data);
                if raw != m.key {
                    self.raw_keys.set(raw, m.key.clone());
                }
            }
        }
        let mut pins: Vec<String> = Vec::new();
        let outcome: Result<bool, String> = match self.gather(jobs, &mut pins, Some(&need)) {
            Ok(media) => match self.ensure_workdir() {
                Ok(workdir) => match MediaFile::write(&media, &workdir) {
                    Ok(new_mf) => {
                        let _ = std::fs::remove_file(&mf.path); // the old file goes with the rewrite
                        mf.path = new_mf.path;
                        mf.media = new_mf.media;
                        mf.with_rows = new_mf.with_rows;
                        Ok(true)
                    }
                    Err(e) => Err(e.to_string()),
                },
                Err(e) => Err(e),
            },
            Err(e) => Err(e),
        };
        // the finally: the pins are released and the raw-key map trimmed, whatever happened — even for a large retry,
        // every key this request gathered is kept through it.
        self.unpin(&pins);
        self.raw_keys.trim();
        outcome
    }

    /// The request's pictures and videos; without bytes those the engine has read before, unless `need` has their
    /// place. `_gather` in `vision.py`.
    fn gather(
        &mut self,
        jobs: &[Job],
        pins: &mut Vec<String>,
        need: Option<&HashSet<usize>>,
    ) -> Result<Vec<Media>, String> {
        let places: Vec<usize> = jobs
            .iter()
            .enumerate()
            .filter(|(_, (kind, _, _))| kind == "image")
            .map(|(i, _)| i)
            .collect();
        let image_data: Vec<Vec<u8>> = places.iter().map(|&i| jobs[i].1.clone()).collect();
        // `need` names jobs; the images get the positions of the places it names.
        let need_images: HashSet<usize> = places
            .iter()
            .enumerate()
            .filter(|&(_, &i)| need.map_or(false, |n| n.contains(&i)))
            .map(|(k, _)| k)
            .collect();
        let encoded = self.encode_pinned(&image_data, pins, &need_images)?;
        let mut images: HashMap<usize, Media> = places.iter().copied().zip(encoded).collect();
        let mut out: Vec<Media> = Vec::with_capacity(jobs.len());
        for (i, (kind, data, opts)) in jobs.iter().enumerate() {
            if kind == "image" {
                out.push(
                    images
                        .remove(&i)
                        .ok_or_else(|| "an image place was not encoded".to_string())?,
                );
            } else {
                out.push(self.encode_video(
                    data,
                    opts.as_ref(),
                    pins,
                    need.map_or(false, |n| n.contains(&i)),
                )?);
            }
        }
        Ok(out)
    }

    /// Write a request's media into the file the engine reads: the engine-side manifest, or — the memory cache's
    /// request — the concatenated publish bytes, or the in-engine manifest naming the engine's handles. `_combine`.
    fn combine(&mut self, _jobs: &[Job], media: &[Media]) -> Result<Combined, String> {
        if !self.media_cache {
            // `jobs` rides along for `supply`, whose half lands with the engine-management port; the file itself
            // needs only the media.
            let workdir = self.ensure_workdir()?;
            let mf = MediaFile::write(media, &workdir).map_err(|e| e.to_string())?;
            return Ok(Combined::File(mf));
        }
        let blobs: Vec<Vec<u8>> = media
            .iter()
            .map(|m| m.blob.clone().unwrap_or_default())
            .collect();
        let mut handles: Vec<Option<String>> = Vec::new();
        if self.in_engine {
            // Each media's engine handle, for the ones whose verified bytes are retained. Python matches by the
            // blob's identity, which holds because a carried blob IS the retained verified blob; the key names the
            // same pairing.
            let media_handles = self.media_handles.lock().unwrap();
            for m in media {
                handles.push(match self.verified_blobs.contains_key(&m.key) {
                    true => media_handles.get(&m.key).cloned(),
                    false => None,
                });
            }
        }
        let all_handles = !handles.is_empty() && handles.iter().all(|h| h.is_some());
        let workdir = self.ensure_workdir()?;
        let combined =
            workdir.join(format!("req-{}.sve", &uuid::Uuid::new_v4().simple().to_string()[..12]));
        let written = (|| -> std::io::Result<()> {
            let mut f = std::fs::File::create(&combined)?;
            if all_handles {
                let joined = handles
                    .iter()
                    .map(|h| h.as_deref().unwrap_or(""))
                    .collect::<Vec<_>>()
                    .join("\n");
                f.write_all(format!("SVM1\n{joined}\n").as_bytes())?;
            } else {
                for blob in &blobs {
                    f.write_all(blob)?;
                }
            }
            Ok(())
        })();
        if let Err(e) = written {
            let _ = std::fs::remove_file(&combined);
            return Err(e.to_string());
        }
        if all_handles {
            // Other in-flight requests may still own manifests; each can retry independently.
            let stale: Vec<String> = handles.iter().filter_map(|h| h.clone()).collect();
            let media_handles = Arc::clone(&self.media_handles);
            let invalidate: Box<dyn Fn() + Send + Sync> = Box::new(move || {
                media_handles
                    .lock()
                    .unwrap()
                    .retain(|_, handle| !stale.contains(handle));
            });
            return Ok(Combined::Manifest(MediaManifest {
                path: combined,
                blobs,
                invalidate,
            }));
        }
        Ok(Combined::Path(combined))
    }

    /// The images encoded with their pins taken, one failure noting the image that produced none. `_encode_pinned`.
    /// The engine path (`--vision dynamic`) batches every cache-missed image into one ENC instead — see
    /// `encode_pinned_batch`.
    fn encode_pinned(
        &mut self,
        images: &[Vec<u8>],
        pins: &mut Vec<String>,
        need: &HashSet<usize>,
    ) -> Result<Vec<Media>, String> {
        if self.in_engine {
            return self.encode_pinned_batch(images, pins, need);
        }
        let mut out: Vec<Media> = Vec::with_capacity(images.len());
        for (i, data) in images.iter().enumerate() {
            match self.encode_one(data, pins, need.contains(&i)) {
                Ok(media) => out.push(media),
                Err(e) => {
                    crate::vision_debug::note(None);
                    return Err(e);
                }
            }
        }
        Ok(out)
    }

    /// Every image whose rows the request has to carry and that is not cached goes to the engine in one ENC, so it
    /// borrows its slots once: the images the engine has read go by name, the cached ones are carried, and the rest
    /// are normalized, written under names of this attempt and encoded in a single batch. The engine path's
    /// `_encode_pinned` in `vision.py`.
    fn encode_pinned_batch(
        &mut self,
        images: &[Vec<u8>],
        pins: &mut Vec<String>,
        need: &HashSet<usize>,
    ) -> Result<Vec<Media>, String> {
        let mut keys: Vec<Option<String>> = Vec::with_capacity(images.len());
        let mut datas: HashMap<String, Vec<u8>> = HashMap::new();
        let mut parsed: HashMap<String, crate::vision_debug::ImageInfo> = HashMap::new();
        let mut named: HashMap<usize, Media> = HashMap::new();
        let mut results: HashMap<String, Media> = HashMap::new();
        let rkeys: Vec<String> = images.iter().map(|d| cache_key(d)).collect();
        let mut need_norm: Vec<(usize, Vec<u8>, String)> = Vec::new();
        for (i, (data, rkey)) in images.iter().zip(&rkeys).enumerate() {
            let nkey = self.raw_keys.get(rkey).map(str::to_string);
            let target = nkey.clone().unwrap_or_else(|| rkey.clone());
            if let Some(known) = self.named(&target, need.contains(&i)) {
                keys.push(Some(known.key.clone()));
                named.insert(i, known);
                continue;
            }
            let nkey = match nkey {
                None => {
                    keys.push(Some(rkey.clone()));
                    datas.insert(rkey.clone(), data.clone());
                    self.pin(rkey, pins);
                    continue;
                }
                Some(nk) => nk,
            };
            // read() left these bytes as they came, so only the cached answer can stand for them: it is read here,
            // as on the sidecar path. Without it the image is normalized again, never encoded as it came.
            if !results.contains_key(&nkey) {
                if let Some(blob) = self.read_verified(&nkey) {
                    results.insert(
                        nkey.clone(),
                        self.carried(&nkey, blob)
                            .ok_or_else(|| "the cached answer vanished".to_string())?,
                    );
                }
            }
            if results.contains_key(&nkey) {
                keys.push(Some(nkey.clone()));
                self.pin(&nkey, pins);
            } else {
                keys.push(None);
                need_norm.push((i, data.clone(), rkey.clone()));
            }
        }
        // normalize outside the cache lock, then key and pin the normalized bytes
        let mut normalized: Vec<(usize, String, Vec<u8>)> = Vec::with_capacity(need_norm.len());
        for (i, data, rkey) in &need_norm {
            let normed = (self.normalize)(data)?;
            normalized.push((*i, rkey.clone(), normed));
        }
        for (i, rkey, data) in &normalized {
            let key = cache_key(data);
            self.raw_keys.set(rkey.clone(), key.clone());
            keys[*i] = Some(key.clone());
            datas.insert(key.clone(), data.clone());
            self.pin(&key, pins);
        }
        // the deduplicated keys of everything not sent by name, in first-use order, as `dict.fromkeys`
        let mut dedup: Vec<String> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        for (i, k) in keys.iter().enumerate() {
            if named.contains_key(&i) {
                continue;
            }
            if let Some(k) = k {
                if seen.insert(k.clone()) {
                    dedup.push(k.clone());
                }
            }
        }
        let mut encode_todo: Vec<String> = Vec::new();
        for k in &dedup {
            if results.contains_key(k) {
                continue;
            }
            match self.read_verified(k) {
                None => encode_todo.push(k.clone()),
                Some(blob) => {
                    results.insert(
                        k.clone(),
                        self.carried(k, blob)
                            .ok_or_else(|| "the cached answer vanished".to_string())?,
                    );
                }
            }
        }
        if encode_todo.is_empty() {
            crate::vision_debug::record_batch(&keys, &media_hits(&named), &media_hits_of(&results), &parsed);
            return Ok(batch_answer(&keys, &named, &results)?);
        }
        // per attempt, as on the sidecar path: the engine holds an image while it reads it
        let tag = uuid::Uuid::new_v4().simple().to_string()[..8].to_string();
        let directory = self.ensure_workdir()?;
        let jobs: Vec<(PathBuf, PathBuf)> = encode_todo
            .iter()
            .map(|k| {
                (
                    directory.join(format!("{k}-{tag}.img")),
                    directory.join(format!("{k}-{tag}.part")),
                )
            })
            .collect();
        let outcome: Result<(), String> = (|| {
            for ((img, _), k) in jobs.iter().zip(&encode_todo) {
                std::fs::write(img, datas.get(k).unwrap_or_else(|| panic!("job key {k} has bytes")))
                    .map_err(|e| e.to_string())?;
            }
            let register = self.media_cache && self.engine.as_ref().map_or(false, |e| e.registers_media());
            let lines = match self.engine.as_mut() {
                Some(engine) => engine.encode_images(&jobs, register),
                None => Err("the engine is not attached".to_string()),
            };
            let lines = lines?;
            for ((k, (_, part)), line) in encode_todo.iter().zip(&jobs).zip(&lines) {
                let info = crate::vision_debug::encoded(line);
                let out = directory.join(format!("{k}.sve"));
                std::fs::rename(part, &out).map_err(|e| e.to_string())?; // published whole
                let (blob, _) = self
                    .remember(k, &out, info.tokens, info.fit)
                    .map_err(|e| e.to_string())?;
                results.insert(
                    k.clone(),
                    self.carried(k, blob)
                        .ok_or_else(|| "the encoded image vanished from the cache".to_string())?,
                );
                parsed.insert(k.clone(), info);
                let handle = line
                    .split_whitespace()
                    .find(|w| w.starts_with("media="))
                    .map(|w| w[6..].to_string());
                if register {
                    if let Some(handle) = handle {
                        self.media_handles.lock().unwrap().insert(k.clone(), handle);
                    }
                }
            }
            Ok(())
        })();
        // the finally: the scratch files go and the batch is recorded whatever happened
        for (img, part) in &jobs {
            let _ = std::fs::remove_file(img);
            let _ = std::fs::remove_file(part);
        }
        crate::vision_debug::record_batch(&keys, &media_hits(&named), &media_hits_of(&results), &parsed);
        outcome?;
        Ok(batch_answer(&keys, &named, &results)?)
    }

    /// One picture: named by the rows the engine read, carried from the cache when its bytes verify, or encoded and
    /// published. `_encode_one` in `vision.py`.
    fn encode_one(
        &mut self,
        data: &[u8],
        pins: &mut Vec<String>,
        needed: bool,
    ) -> Result<Media, String> {
        let rkey = cache_key(data);
        let nkey = self.raw_keys.get(&rkey).map(str::to_string);
        let target = nkey.clone().unwrap_or_else(|| rkey.clone());
        if let Some(named) = self.named(&target, needed) {
            let (tokens, fit) = media_tokens(&named);
            crate::vision_debug::hit(tokens, fit);
            return Ok(named);
        }
        if let Some(nk) = &nkey {
            if let Some(blob) = self.read_verified(nk) {
                self.pin(nk, pins);
                let carried = self
                    .carried(nk, blob)
                    .ok_or_else(|| "the cached answer vanished".to_string())?;
                let (tokens, fit) = media_tokens(&carried);
                crate::vision_debug::hit(tokens, fit);
                return Ok(carried);
            }
        }
        let (data, key) = if nkey.is_some() {
            let data = (self.normalize)(data)?;
            let key = cache_key(&data);
            (data, key)
        } else {
            (data.to_vec(), rkey.clone())
        };
        self.pin(&key, pins);
        if let Some(blob) = self.read_verified(&key) {
            let carried = self
                .carried(&key, blob)
                .ok_or_else(|| "the cached answer vanished".to_string())?;
            let (tokens, fit) = media_tokens(&carried);
            crate::vision_debug::hit(tokens, fit);
            return Ok(carried);
        }
        // the image and the encoder's answer are written under names of this attempt: the encoder holds the image
        // while it reads it, so a second attempt at the same image must not write under that open handle
        let tag = uuid::Uuid::new_v4().simple().to_string()[..8].to_string();
        let directory = self.ensure_workdir()?;
        let img = directory.join(format!("{key}-{tag}.img"));
        let part = directory.join(format!("{key}-{tag}.part"));
        let out = directory.join(format!("{key}.sve"));
        std::fs::write(&img, &data).map_err(|e| e.to_string())?;
        let line = (self.enc)(&img, &part);
        let _ = std::fs::remove_file(&img); // also when the pipe is gone
        let line = line?;
        if !line.starts_with("OK") {
            let _ = std::fs::remove_file(&part);
            let detail = if line.starts_with("ERR") {
                line.get(4..).unwrap_or("")
            } else {
                "the vision encoder stopped"
            };
            return Err(format!("the image could not be read: {detail}"));
        }
        std::fs::rename(&part, &out).map_err(|e| e.to_string())?; // published whole: a reader never sees half of it
        let info = crate::vision_debug::encoded(&line);
        let (blob, _) = self
            .remember(&key, &out, info.tokens, info.fit)
            .map_err(|e| e.to_string())?;
        crate::vision_debug::note(Some(info));
        self.carried(&key, blob)
            .ok_or_else(|| "the encoded image vanished from the cache".to_string())
    }

    /// One video through ENCV, cached by its bytes and the sampling asked for. `_encode_video` in `vision.py`.
    fn encode_video(
        &mut self,
        data: &[u8],
        opts: Option<&BTreeMap<String, Value>>,
        pins: &mut Vec<String>,
        needed: bool,
    ) -> Result<Media, String> {
        let empty = BTreeMap::new();
        let words = video_words(opts.unwrap_or(&empty));
        // Hashed in place, without copying the entire clip on each follow-up turn.
        let mut hasher = Sha256::new();
        hasher.update(data);
        hasher.update([0u8]); // the separator that keeps a video's key apart from an image's
        hasher.update(words.as_bytes());
        let mut digest_hex = String::with_capacity(64);
        for b in hasher.finalize() {
            digest_hex.push_str(&format!("{b:02x}"));
        }
        let key = format!("v-{}", &digest_hex[..32]);
        if let Some(named) = self.named(&key, needed) {
            return Ok(named);
        }
        self.pin(&key, pins);
        if let Some(blob) = self.read_verified(&key) {
            if self.videos.contains_key(&key) {
                return self
                    .carried(&key, blob)
                    .ok_or_else(|| "the cached video vanished".to_string());
            }
        }
        let tag = uuid::Uuid::new_v4().simple().to_string()[..8].to_string();
        let directory = self.ensure_workdir()?;
        let vid = directory.join(format!("{key}-{tag}.vid"));
        let part = directory.join(format!("{key}-{tag}.part"));
        let out = directory.join(format!("{key}.sve"));
        std::fs::write(&vid, data).map_err(|e| e.to_string())?;
        let line = if self.in_engine {
            // ENCV over the engine's own pipe: the engine borrows its slots once for the video's groups.
            match self.engine.as_mut() {
                Some(engine) => engine.encode_video(&vid, &part, &words),
                None => Err("the engine is not attached".to_string()),
            }
        } else {
            (self.encv)(&vid, &part, &words)
        };
        let _ = std::fs::remove_file(&vid);
        let line = line?;
        if !line.starts_with("OK") {
            let _ = std::fs::remove_file(&part);
            let detail = if line.starts_with("ERR") {
                line.get(4..).unwrap_or("")
            } else {
                "the vision encoder stopped"
            };
            return Err(format!("the video could not be read: {detail}"));
        }
        std::fs::rename(&part, &out).map_err(|e| e.to_string())?; // published whole
        let rows = crate::media_file::video_rows(&line);
        self.videos.insert(key.clone(), rows.clone());
        let (blob, _) = self
            .remember(&key, &out, rows.groups * rows.rows, None)
            .map_err(|e| e.to_string())?;
        self.carried(&key, blob)
            .ok_or_else(|| "the encoded video vanished from the cache".to_string())
    }
}

/// The encoder's scratch directory: images in, embeddings out, shared with the encoder process by path. The Windows
/// Low-integrity labeled folder applies only when `os.name == "nt"`, so the ordinary private folder is all this needs
/// here. `_vision_dir` in `vision.py`.
fn vision_dir() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("basalt-vision-{}", uuid::Uuid::new_v4().simple()));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

/// How to start the `basalt-vision` encoder: its command line and its environment. The restart tuple — Python's
/// `spawn` is `(args, log, env)`; the log is the encoder's stderr, which this build sends to `/dev/null`.
#[derive(Clone, Debug)]
pub struct SpawnSpec {
    /// The encoder's command line: the binary and its arguments, exactly as it will be `exec`'d.
    pub args: Vec<String>,
    /// The encoder's whole environment, replacing the server's; `None` inherits it. `vision_env` builds it.
    pub env: Option<BTreeMap<String, String>>,
}

/// The pipe to the `basalt-vision` encoder. One implementation talks to the real subprocess
/// (`SubprocessPipe`); the tests swap in an in-memory fake. Python's `Vision.proc` stdin/stdout.
pub trait SidecarPipe {
    /// One line to the encoder's stdin, flushed. `Err` when the pipe is broken: the encoder has stopped.
    fn write(&mut self, line: &str) -> Result<(), ()>;
    /// One line back from the encoder, waiting at most `timeout`. `Ok(None)` is end of output; `Err` is a silent
    /// encoder (a timeout), which the caller kills.
    fn read(&mut self, timeout: Duration) -> Result<Option<String>, ()>;
    /// Whether the encoder process is still running.
    fn alive(&mut self) -> bool;
    /// Close the encoder's stdin: it sees end of input and finishes its work.
    fn close_stdin(&mut self);
    /// Wait up to `timeout` for the encoder to exit on its own; `true` when it did.
    fn wait_exit(&mut self, timeout: Duration) -> bool;
    /// Kill, reap and close the encoder: its pipes go with it.
    fn cleanup(&mut self);
}

/// The real `basalt-vision` subprocess: its stdin is written to, its stdout is read a line at a time by a helper
/// thread (so a read can time out), and its life is the process's.
struct SubprocessPipe {
    child: Option<std::process::Child>,
    stdin: Option<std::process::ChildStdin>,
    rx: Option<std::sync::mpsc::Receiver<String>>,
}

impl SubprocessPipe {
    /// Start the encoder and hand back its pipe. Its stdout is pumped into a channel by a helper thread, so
    /// `read` can time out; the thread ends when the encoder's output does.
    fn spawn(spec: &SpawnSpec) -> Result<Self, String> {
        let mut command = std::process::Command::new(
            spec.args
                .first()
                .ok_or("the vision encoder has no command")?,
        );
        command.args(&spec.args[1..]);
        if let Some(env) = &spec.env {
            command.env_clear();
            for (name, value) in env {
                command.env(name, value);
            }
        }
        command
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null());
        let mut child = crate::lifeline::spawn_anchored(command)
            .map_err(|e| format!("the vision encoder did not start: {}", e))?;
        let stdout = child.stdout.take();
        let stdin = child.stdin.take();
        let (tx, rx) = std::sync::mpsc::channel::<String>();
        if let Some(stdout) = stdout {
            std::thread::spawn(move || {
                let mut reader = std::io::BufReader::new(stdout);
                loop {
                    let mut line = String::new();
                    match std::io::BufRead::read_line(&mut reader, &mut line) {
                        Ok(0) | Err(_) => break,
                        Ok(_) => {
                            let line = line.trim_end_matches(['\n', '\r']).to_string();
                            if tx.send(line).is_err() {
                                break;
                            }
                        }
                    }
                }
            });
        }
        Ok(SubprocessPipe {
            child: Some(child),
            stdin,
            rx: Some(rx),
        })
    }
}

impl SidecarPipe for SubprocessPipe {
    fn write(&mut self, line: &str) -> Result<(), ()> {
        let stdin = self.stdin.as_mut().ok_or(())?;
        stdin.write_all(line.as_bytes()).map_err(|_| ())?;
        stdin.flush().map_err(|_| ())
    }
    fn read(&mut self, timeout: Duration) -> Result<Option<String>, ()> {
        let rx = match self.rx.as_ref() {
            Some(rx) => rx,
            None => return Ok(None),
        };
        match rx.recv_timeout(timeout) {
            Ok(line) => Ok(Some(line)),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => Err(()),
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => Ok(None),
        }
    }
    fn alive(&mut self) -> bool {
        match self.child.as_mut() {
            Some(child) => matches!(child.try_wait(), Ok(None)),
            None => false,
        }
    }
    fn close_stdin(&mut self) {
        // Dropping the only stdin handle closes the pipe: the encoder sees end of input.
        self.stdin = None;
    }
    fn wait_exit(&mut self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        loop {
            let exited = match self.child.as_mut() {
                Some(child) => match child.try_wait() {
                    Ok(Some(_)) | Err(_) => true,
                    Ok(None) => false,
                },
                None => true,
            };
            if exited {
                return true;
            }
            if Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }
    fn cleanup(&mut self) {
        if let Some(child) = self.child.as_mut() {
            let _ = child.kill();
        }
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let done = match self.child.as_mut() {
                Some(child) => matches!(child.try_wait(), Ok(Some(_)) | Err(_)),
                None => true,
            };
            if done || Instant::now() >= deadline {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        self.child = None;
        self.stdin = None;
        self.rx = None;
    }
}

/// The `basalt-vision` encoder subprocess and its life: the `READY`/`VIDEO` start handshake, the `ENC`/`ENCV`
/// round trips, and the `QUIT`/restart/unload lifecycle. `Vision.proc` and its `_start`/`_enc`/`_encv`/`_quit`
/// methods in `vision.py`; a `Vision` carrying one delegates its encoder to it.
pub struct Sidecar {
    /// How to start the encoder, kept for `restart`.
    spawn: SpawnSpec,
    /// The encoder's pipe, None when it is not running.
    pipe: Option<Box<dyn SidecarPipe>>,
    /// Whether the encoder has been stopped deliberately; `alive` is False until a fresh `start`.
    stopped: bool,
    /// Whether the encoder reads video, from its `VIDEO` start line: "on ..." or "off ...", None before it has
    /// said.
    video: Option<String>,
    /// How long the last start took to answer `READY`, in seconds.
    ready_s: f64,
}

impl Sidecar {
    /// A sidecar that has not started: `spawn` is kept for `restart`, and there is no pipe yet.
    pub fn new(spawn: SpawnSpec) -> Self {
        Sidecar {
            spawn,
            pipe: None,
            stopped: true,
            video: None,
            ready_s: 0.0,
        }
    }

    #[cfg(test)]
    fn with_pipe(spawn: SpawnSpec, pipe: Box<dyn SidecarPipe>) -> Self {
        Sidecar {
            spawn,
            pipe: Some(pipe),
            stopped: true,
            video: None,
            ready_s: 0.0,
        }
    }

    /// Start the encoder and wait for `READY`. `Vision._start`.
    pub fn start(&mut self) -> Result<(), String> {
        let pipe = SubprocessPipe::spawn(&self.spawn)?;
        self.start_with(Box::new(pipe))
    }

    /// The start handshake over an already-spawned `pipe`: read its first line, take a `VIDEO ...` line if it
    /// leads, and require `READY`. Any failure stops the sidecar and cleans the pipe up. `Vision._start`.
    fn start_with(&mut self, pipe: Box<dyn SidecarPipe>) -> Result<(), String> {
        let started = Instant::now();
        self.pipe = Some(pipe);
        let mut line = match self.read_line(
            Duration::from_secs_f64(VISION_READY_S),
            "the vision encoder did not start",
        ) {
            Ok(line) => line,
            Err(message) => {
                self.fail();
                return Err(message);
            }
        };
        if line.starts_with("VIDEO ") {
            self.video = Some(line[6..].trim().to_string());
            line = match self.read_line(
                Duration::from_secs_f64(VISION_READY_S),
                "the vision encoder did not start",
            ) {
                Ok(line) => line,
                Err(message) => {
                    self.fail();
                    return Err(message);
                }
            };
        }
        if !line.starts_with("READY") {
            self.fail();
            return Err(format!("the vision encoder did not start: {}", line.trim()));
        }
        self.ready_s = started.elapsed().as_secs_f64();
        self.stopped = false;
        Ok(())
    }

    /// One line from the encoder, waiting at most `timeout`. End of output is an empty line; a silent encoder is
    /// an `Err` carrying the message Python's `_readline` raises after killing it. `Vision._readline`.
    fn read_line(&mut self, timeout: Duration, what: &str) -> Result<String, String> {
        let pipe = match self.pipe.as_mut() {
            Some(pipe) => pipe,
            None => return Ok(String::new()),
        };
        match pipe.read(timeout) {
            Ok(Some(line)) => Ok(line),
            Ok(None) => Ok(String::new()),
            Err(()) => Err(format!(
                "{}: it said nothing for {} s",
                what,
                timeout.as_secs()
            )),
        }
    }

    /// One ENC round trip with the sidecar: its `OK <n> ...` or `ERR ...` line. `Vision._enc`.
    pub fn enc(&mut self, img: &Path, out: &Path) -> Result<String, String> {
        if self.pipe.is_none() {
            self.stopped = true;
            return Ok(String::new());
        }
        let (img, out) = match self.quote_paths(img, out) {
            Some(paths) => paths,
            None => return self.stopped_empty(),
        };
        self.round_trip(
            format!("ENC {} {}\n", img, out),
            "the image could not be read",
        )
    }

    /// One ENCV round trip with the sidecar: its `OK <groups> ...` or `ERR ...` line. `Vision._encv`.
    pub fn encv(&mut self, vid: &Path, out: &Path, words: &str) -> Result<String, String> {
        if self.pipe.is_none() {
            self.stopped = true;
            return Ok(String::new());
        }
        let (vid, out) = match self.quote_paths(vid, out) {
            Some(paths) => paths,
            None => return self.stopped_empty(),
        };
        let line = format!("ENCV {} {} {}", vid, out, words);
        self.round_trip(
            format!("{}\n", line.trim_end()),
            "the video could not be read",
        )
    }

    /// Write one line and read the encoder's answer to it — the shared shape of `enc` and `encv`.
    fn round_trip(&mut self, line: String, what: &str) -> Result<String, String> {
        if !self.write_line(&line) {
            return self.stopped_empty();
        }
        let answer = match self.read_line(Duration::from_secs_f64(VISION_ENCODE_S), what) {
            Ok(line) => line,
            Err(message) => {
                self.fail();
                return Err(message);
            }
        };
        let line = answer.trim().to_string();
        if line.is_empty() {
            self.stopped = true;
            self.cleanup();
        }
        Ok(line)
    }

    /// The two paths quoted for an encoder line, or None when a path cannot be quoted — Python's `_enc`/`_encv`
    /// catch that `ValueError` and report it as a stopped encoder.
    fn quote_paths(&self, first: &Path, second: &Path) -> Option<(String, String)> {
        let first_lossy = first.to_string_lossy();
        let second_lossy = second.to_string_lossy();
        let first = enc_path(&first_lossy).ok()?;
        let second = enc_path(&second_lossy).ok()?;
        Some((first, second))
    }

    /// Write one line to the encoder's stdin; False when the pipe is broken and the encoder has stopped.
    fn write_line(&mut self, line: &str) -> bool {
        match self.pipe.as_mut() {
            Some(pipe) => pipe.write(line).is_ok(),
            None => false,
        }
    }

    /// Report a stopped encoder: an empty line, with the pipe cleaned up — what Python's `_enc` returns when the
    /// write fails or a path cannot be quoted.
    fn stopped_empty(&mut self) -> Result<String, String> {
        self.stopped = true;
        self.cleanup();
        Ok(String::new())
    }

    /// Mark the encoder stopped and clean its pipe up, as every failure path in `vision.py` does.
    fn fail(&mut self) {
        self.stopped = true;
        self.cleanup();
    }

    /// Kill, reap and drop the encoder's pipe. `Vision._cleanup_proc`.
    fn cleanup(&mut self) {
        if let Some(mut pipe) = self.pipe.take() {
            pipe.cleanup();
        }
    }

    /// Ask the encoder to finish and exit, then clean it up. `Vision._quit`.
    fn quit(&mut self) {
        let mut pipe = match self.pipe.take() {
            Some(pipe) => pipe,
            None => return,
        };
        if pipe.alive() {
            let _ = pipe.write("QUIT\n");
            pipe.close_stdin();
            let _ = pipe.wait_exit(Duration::from_secs(10));
        }
        pipe.cleanup();
    }

    /// Whether the encoder is running: not stopped, and its process is up. `Vision.alive`.
    pub fn alive(&mut self) -> bool {
        !self.stopped && self.pipe.as_mut().map_or(false, |pipe| pipe.alive())
    }

    /// Whether the encoder reads video ("on ..." / "off ..."); None before it has said. `Vision.video_state`.
    pub fn video_state(&self) -> Option<String> {
        self.video.clone()
    }

    /// Stop the encoder; encoded images stay cached on disk. `Vision.unload`.
    pub fn unload(&mut self) {
        self.quit();
        self.stopped = true;
    }

    /// Start the encoder again, keeping the cache. `Vision.restart`.
    pub fn restart(&mut self) -> Result<(), String> {
        self.cleanup();
        self.start()
    }
}

#[cfg(test)]
#[path = "../test/test_vision.rs"]
mod tests;
