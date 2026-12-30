//! GPU pools: `pool_plans` and `replica_configs` (serve/server.py:144-189).
//!
//! A `gpu-mode pool` model gets one engine per GPU. [`pool_plans`] resolves each replica as a
//! single-GPU engine through the engine's `--gpu-plan` (Python's `pool_plans`, server.py:144-159);
//! [`replica_configs`] gives each replica its own CUDA view, engine log and disk conversation
//! cache (Python's `replica_configs`, server.py:162-189). Both are pure over the engine's answers:
//! the plan resolution goes through the same `run` seam [`crate::vision::model_plan`] takes, so
//! the tests answer plans without a process and need no GPU.

use crate::vision::{self, PlanRun};
use serde_json::{json, Value};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

/// Resolve each replica as a single-GPU engine, including CUDA visibility and model flag
/// validation (Python's `pool_plans`, server.py:144-159): `gpu all` asks the engine for its
/// first plan, reads its `visible_count`, and resolves one plan per visible card; any other
/// setting names the cards it wants, comma-separated. Every selection must refer to a distinct
/// physical GPU — the `smi` number when the card has one, its `token` otherwise (server.py:156-159).
///
/// DEVIATION: Python indexes `plan["cards"][0]` and `card["smi"]` directly, so a plan without
/// cards raises `IndexError` and one without `smi` a `KeyError`; here both read as an `Err` naming
/// the missing card. The identity comparison prefixes the kind (`smi=`/`token=`) because Python's
/// set compares an `int` and a `str` as never equal, and a bare token could otherwise read as a
/// card number here.
pub fn pool_plans(
    run: &mut dyn FnMut(&[String]) -> Result<PlanRun, String>,
    engine_bin: &str,
    path: &str,
    gpu: &Value,
    words: &[String],
) -> Result<Vec<Value>, String> {
    let requested = vision::gpu_text(gpu);
    let mut plans: Vec<Value> = Vec::new();
    if requested == "all" {
        let first = vision::model_plan(
            run,
            engine_bin,
            path,
            &json!("0"),
            words,
            &Value::Null,
            &Value::Null,
        )?;
        let count = first.get("visible_count").and_then(Value::as_i64).unwrap_or(0);
        if count < 2 {
            return Err("gpu-mode pool: gpu all needs two or more visible GPUs".to_string());
        }
        plans.push(first);
        for i in 1..count {
            plans.push(vision::model_plan(
                run,
                engine_bin,
                path,
                &json!(i.to_string()),
                words,
                &Value::Null,
                &Value::Null,
            )?);
        }
    } else {
        for card in requested.split(',') {
            plans.push(vision::model_plan(
                run,
                engine_bin,
                path,
                &json!(card.trim()),
                words,
                &Value::Null,
                &Value::Null,
            )?);
        }
    }
    let mut identities: Vec<String> = Vec::with_capacity(plans.len());
    for plan in &plans {
        let card = plan
            .get("cards")
            .and_then(Value::as_array)
            .and_then(|cards| cards.first())
            .ok_or_else(|| "gpu-mode pool: the engine's plan names no cards".to_string())?;
        let identity = match card.get("smi").and_then(Value::as_i64) {
            Some(smi) if smi >= 0 => format!("smi={smi}"),
            _ => format!(
                "token={}",
                card.get("token").and_then(Value::as_str).unwrap_or("")
            ),
        };
        identities.push(identity);
    }
    let unique: HashSet<&String> = identities.iter().collect();
    if unique.len() != identities.len() {
        return Err("gpu-mode pool: GPU selections must refer to distinct physical GPUs".to_string());
    }
    Ok(plans)
}

/// What one model's pool reduces to per replica: the fields [`replica_configs`] transforms, the
/// Python `cfg` dict's pool-relevant keys (server.py:162-189).
pub struct ReplicaBase<'a> {
    /// The model's `--gpu-plan` answers, one per replica (Python's `cfg["pool_plans"]`).
    pub plans: &'a [Value],
    /// The model's engine words WITHOUT the `--gpu` pair: Python's pool models carry no `--gpu`
    /// in `cfg["args"]` — `check_model` adds it only outside a pool (server.py:290-292) — and
    /// each replica adds its own `--gpu 0` (server.py:172). Use [`strip_gpu_flags`] on the
    /// configured words to get these.
    pub args: &'a [String],
    /// Python's `cfg["items"]` — the model's start-up items (server.py:188 appends the tag).
    pub items: &'a [String],
    /// Python's `cfg["log"]` (server.py:173, 185); `None` when the engine runs without a log
    /// file, which is what the ported start-up does today.
    pub log: Option<&'a Path>,
    /// Python's `cfg["max_running_cards"]` (server.py:168): one slot count per card, in gpu
    /// order, when the launch gave a per-card list; `None` otherwise.
    pub max_running_cards: Option<&'a [i64]>,
}

/// One replica's derived settings — the Python replica `cfg` (server.py:183-189) as the fields
/// the start-up reads.
#[derive(Debug, Clone)]
pub struct ReplicaSpec {
    /// The base words plus `--gpu 0` (server.py:172) with the per-card slot count and the
    /// per-card conversation cache directory (server.py:173-179).
    pub args: Vec<String>,
    /// The per-card engine log: the base log's stem suffixed (server.py:173, 185).
    pub log: Option<PathBuf>,
    /// Python's replica `cfg["gpu"]` — `plan["devices"]`, the card's `CUDA_VISIBLE_DEVICES`
    /// spelling (server.py:184).
    pub devices: Value,
    /// Python's replica `cfg["gpu_smi"]` — `[card["smi"]]` (server.py:184).
    pub gpu_smi: Vec<i64>,
    /// Python's `cfg["ram_table_share"]` (server.py:166, 184): every replica of one pool shares
    /// the token, so the engines share one RAM table.
    pub share: String,
    /// Python's replica `cfg["start_lines"]` — the plan's own notes (server.py:187).
    pub start_lines: Vec<String>,
    /// Python's replica `cfg["items"]` — the model's items plus `pool replica <suffix>`
    /// (server.py:188).
    pub items: Vec<String>,
}

/// Python's `f"pool-{os.getpid()}-{secrets.token_hex(6)}"` (server.py:166).
pub fn share_token(pid: u32, nonce: &str) -> String {
    format!("pool-{pid}-{nonce}")
}

/// `secrets.token_hex(6)`'s share-token suffix: six random bytes as twelve hex digits.
pub fn random_nonce() -> String {
    let mut bytes = [0u8; 6];
    if getrandom::getrandom(&mut bytes).is_err() {
        // Python's `secrets` cannot fail; a clock-and-pid mix keeps the token distinct per start.
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        let value = nanos ^ ((std::process::id() as u64) << 32);
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = (value >> (8 * i)) as u8;
        }
    }
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Give each replica its own CUDA view, engine log and disk conversation cache (Python's
/// `replica_configs`, server.py:162-189). Python returns `[cfg]` unchanged when the model has no
/// `pool_plans` (server.py:164-165); that single-cfg case is the caller's plain single-engine
/// path, so an empty `plans` yields no specs here.
///
/// `nonce` is [`random_nonce`]'s twelve hex digits; the share token is
/// `pool-<pid>-<nonce>` (server.py:166).
pub fn replica_configs(base: &ReplicaBase, nonce: &str) -> Result<Vec<ReplicaSpec>, String> {
    let share = share_token(std::process::id(), nonce);
    let mut replicas: Vec<ReplicaSpec> = Vec::with_capacity(base.plans.len());
    for (i, plan) in base.plans.iter().enumerate() {
        let card = plan
            .get("cards")
            .and_then(Value::as_array)
            .and_then(|cards| cards.first())
            .ok_or_else(|| "gpu-mode pool: the engine's plan names no cards".to_string())?;
        let smi = card.get("smi").and_then(Value::as_i64).unwrap_or(-1);
        let visible = card.get("visible").and_then(Value::as_i64).unwrap_or(-1);
        // server.py:171: the card's nvidia-smi number when it has one, its visible index otherwise.
        let suffix = format!("gpu-{}", if smi >= 0 { smi } else { visible });
        // server.py:172: each replica sees only its own card, so it is always GPU 0 to itself.
        let mut args = base.args.to_vec();
        args.push("--gpu".to_string());
        args.push("0".to_string());
        if let Some(cards) = base.max_running_cards.filter(|cards| !cards.is_empty()) {
            // server.py:173-179: this card's own slot count in place of the shared (largest) one.
            if let Some(count) = cards.get(i) {
                // Python's `args.index("--max-running")` reads the FIRST occurrence (server.py:176).
                match args.iter().position(|w| w == "--max-running") {
                    Some(at) if at + 1 < args.len() => args[at + 1] = count.to_string(),
                    _ => {
                        args.push("--max-running".to_string());
                        args.push(count.to_string());
                    }
                }
            }
        }
        // server.py:178-179: a conversation cache gets a per-card directory; the engine's parser
        // lets a later flag win, so the replica's own directory rides last.
        if let Some(where_) = crate::flags::flag_value(&args, "--conversation-cache-dir") {
            let dir = Path::new(where_).join(&suffix);
            args.push("--conversation-cache-dir".to_string());
            args.push(dir.to_string_lossy().into_owned());
        }
        // server.py:173, 185: `log.with_stem(f"{log.stem}-{suffix}")`.
        let log = base.log.map(|log| {
            let stem = log
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();
            let ext = log
                .extension()
                .map(|e| format!(".{}", e.to_string_lossy()))
                .unwrap_or_default();
            log.with_file_name(format!("{stem}-{suffix}{ext}"))
        });
        // server.py:187: the plan's own notes are the replica's start lines.
        let start_lines = plan
            .get("notes")
            .and_then(Value::as_array)
            .map(|notes| notes.iter().map(note_text).collect())
            .unwrap_or_default();
        // server.py:188: the model's items plus the replica's tag.
        let mut items = base.items.to_vec();
        items.push(format!("pool replica {suffix}"));
        replicas.push(ReplicaSpec {
            args,
            log,
            devices: plan.get("devices").cloned().unwrap_or(Value::Null),
            gpu_smi: vec![smi],
            share: share.clone(),
            start_lines,
            items,
        });
    }
    Ok(replicas)
}

/// A plan note as printed text: Python prints `plan.get("notes") or []` as-is (server.py:187).
fn note_text(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

/// Strip the three GPU flag pairs from a pool model's engine words. Python's `check_model`
/// adds `--gpu`, `--gpu-mode` and `--gpu-share` to `cfg["args"]` only OUTSIDE a pool
/// (server.py:286-290, guarded by `if "pool_plans" not in cfg`), so a pool's replicas carry
/// none of them: each replica adds its own `--gpu 0` (`replica_configs`, server.py:172) and
/// the mode stays server-side. The pair must not ride into the replica because the engine's
/// serve mode rejects `--gpu-mode pool` — it expects peer, split or tensor (the engine's
/// `--gpu-plan` probe mode is the one that reads `pool`).
pub fn strip_gpu_flags(args: &[String]) -> Vec<String> {
    const FLAGS: [&str; 3] = ["--gpu", "--gpu-mode", "--gpu-share"];
    let mut out: Vec<String> = Vec::with_capacity(args.len());
    let mut at = 0;
    while at < args.len() {
        if FLAGS.contains(&args[at].as_str()) && at + 1 < args.len() {
            at += 2;
            continue;
        }
        out.push(args[at].clone());
        at += 1;
    }
    out
}

#[cfg(test)]
#[path = "../test/test_gpu_pool.rs"]
mod tests;
