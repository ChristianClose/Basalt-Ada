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
mod tests {
    use super::*;

    /// The `--gpu` value a `--gpu-plan` command asked about.
    fn gpu_of(cmd: &[String]) -> String {
        cmd.iter()
            .position(|w| w == "--gpu")
            .and_then(|at| cmd.get(at + 1))
            .cloned()
            .unwrap_or_default()
    }

    /// One card's plan JSON, as the engine's `--gpu-plan` answers it.
    fn plan_json(smi: i64, token: &str, visible: i64, device: &str, notes: Value) -> Value {
        json!({
            "cards": [ { "smi": smi, "token": token, "visible": visible } ],
            "devices": [device],
            "visible_count": 2,
            "notes": notes,
        })
    }

    fn ok_plan(plan: &Value) -> Result<PlanRun, String> {
        Ok(PlanRun {
            returncode: 0,
            stdout: format!("{plan}\n"),
            stderr: String::new(),
        })
    }

    #[test]
    fn pool_plans_all_needs_two_gpus() {
        // server.py:148-150: `gpu all` on one visible GPU is refused.
        let mut run = |_cmd: &[String]| -> Result<PlanRun, String> {
            ok_plan(&json!({
                "cards": [ { "smi": 0, "token": "GPU-A", "visible": 0 } ],
                "devices": ["0"],
                "visible_count": 1,
            }))
        };
        let err = pool_plans(&mut run, "basalt", "/m.basalt", &json!("all"), &[]).unwrap_err();
        assert_eq!(err, "gpu-mode pool: gpu all needs two or more visible GPUs");
    }

    #[test]
    fn pool_plans_all_resolves_every_visible_card() {
        // server.py:151-153: one plan per visible card, card "0" first.
        let mut seen: Vec<String> = Vec::new();
        let mut calls = 0;
        let mut run = |cmd: &[String]| -> Result<PlanRun, String> {
            seen.push(gpu_of(cmd));
            calls += 1;
            let card = gpu_of(cmd).parse::<i64>().unwrap_or(0);
            Ok(PlanRun {
                returncode: 0,
                stdout: format!(
                    "{}\n",
                    json!({
                        "cards": [ { "smi": card, "token": format!("GPU-{card}"), "visible": card } ],
                        "devices": [card.to_string()],
                        "visible_count": if calls == 1 { 3 } else { 1 },
                    })
                ),
                stderr: String::new(),
            })
        };
        let plans = pool_plans(&mut run, "basalt", "/m.basalt", &json!("all"), &[]).unwrap();
        assert_eq!(plans.len(), 3);
        assert_eq!(seen, vec!["0", "1", "2"]);
    }

    #[test]
    fn pool_plans_explicit_list_trims_each_card() {
        // server.py:155: each comma-separated selection is stripped before it is asked about.
        let mut seen: Vec<String> = Vec::new();
        let mut run = |cmd: &[String]| -> Result<PlanRun, String> {
            let card = gpu_of(cmd);
            seen.push(card.clone());
            ok_plan(&plan_json(
                card.parse().unwrap_or(0),
                &format!("GPU-{card}"),
                card.parse().unwrap_or(0),
                &card,
                json!([]),
            ))
        };
        let plans = pool_plans(&mut run, "basalt", "/m.basalt", &json!(" 0 , 1 "), &[]).unwrap();
        assert_eq!(plans.len(), 2);
        assert_eq!(seen, vec!["0", "1"]);
    }

    #[test]
    fn pool_plans_refuses_a_card_named_twice() {
        // server.py:156-159: two selections onto one physical GPU.
        let mut run = |_cmd: &[String]| -> Result<PlanRun, String> {
            ok_plan(&plan_json(0, "GPU-A", 0, "0", json!([])))
        };
        let err = pool_plans(&mut run, "basalt", "/m.basalt", &json!("0,0"), &[]).unwrap_err();
        assert_eq!(
            err,
            "gpu-mode pool: GPU selections must refer to distinct physical GPUs"
        );
    }

    #[test]
    fn pool_plans_tells_token_only_cards_apart() {
        // server.py:157: a card without an smi number is identified by its token.
        let mut run = |cmd: &[String]| -> Result<PlanRun, String> {
            let card = gpu_of(cmd);
            ok_plan(&plan_json(-1, &format!("GPU-{card}"), 0, &card, json!([])))
        };
        let plans = pool_plans(&mut run, "basalt", "/m.basalt", &json!("A,B"), &[]).unwrap();
        assert_eq!(plans.len(), 2);
        // The same token twice is one physical GPU, whatever the selections named.
        let mut same = |_cmd: &[String]| -> Result<PlanRun, String> {
            ok_plan(&plan_json(-1, "GPU-SAME", 0, "X", json!([])))
        };
        let err = pool_plans(&mut same, "basalt", "/m.basalt", &json!("X,Y"), &[]).unwrap_err();
        assert_eq!(
            err,
            "gpu-mode pool: GPU selections must refer to distinct physical GPUs"
        );
    }

    #[test]
    fn pool_plans_propagates_the_engine_refusal() {
        // server.py:151-155: the engine's `error:` line is the plan's ValueError.
        let mut run = |_cmd: &[String]| -> Result<PlanRun, String> {
            Ok(PlanRun {
                returncode: 1,
                stdout: String::new(),
                stderr: "error: no such card\n".to_string(),
            })
        };
        let err = pool_plans(&mut run, "basalt", "/m.basalt", &json!("0,1"), &[]).unwrap_err();
        assert!(err.contains("no such card"), "{err}");
    }

    #[test]
    fn pool_plans_refuses_a_plan_with_no_cards() {
        let mut run = |_cmd: &[String]| -> Result<PlanRun, String> {
            ok_plan(&json!({ "devices": [], "visible_count": 2 }))
        };
        let err = pool_plans(&mut run, "basalt", "/m.basalt", &json!("0,1"), &[]).unwrap_err();
        assert!(err.contains("names no cards"), "{err}");
    }

    #[test]
    fn replica_configs_gives_each_replica_its_own_view() {
        // server.py:162-189: every replica's words, log, cache directory, items and notes.
        let plans = vec![
            json!({
                "cards": [ { "smi": 5, "token": "GPU-A", "visible": 0 } ],
                "devices": ["5"],
                "notes": ["note five"],
            }),
            json!({
                "cards": [ { "smi": -1, "token": "GPU-B", "visible": 2 } ],
                "devices": ["GPU-B"],
                "notes": [],
            }),
        ];
        let args: Vec<String> = ["--model", "/m.basalt", "--max-running", "8", "--conversation-cache-dir", "/tmp/cc"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let items: Vec<String> = ["--serve"].iter().map(|s| s.to_string()).collect();
        let log = Path::new("/var/log/basalt/model.log");
        let cards = [5i64, 3];
        let base = ReplicaBase {
            plans: &plans,
            args: &args,
            items: &items,
            log: Some(log),
            max_running_cards: Some(&cards),
        };
        let specs = replica_configs(&base, "abc123def456").unwrap();
        assert_eq!(specs.len(), 2);
        let first = &specs[0];
        // server.py:172: the replica is always GPU 0 to itself.
        assert!(first
            .args
            .windows(2)
            .any(|w| w[0] == "--gpu" && w[1] == "0"));
        // server.py:176: this card's own slot count replaces the shared one in place.
        assert!(first
            .args
            .windows(2)
            .any(|w| w[0] == "--max-running" && w[1] == "5"));
        // server.py:178-179: the conversation cache gets a per-card directory, riding last.
        assert!(first
            .args
            .windows(2)
            .any(|w| w[0] == "--conversation-cache-dir" && w[1] == "/tmp/cc/gpu-5"));
        assert_eq!(
            first.args.last().unwrap(),
            "/tmp/cc/gpu-5",
            "the replica's own cache directory rides last"
        );
        // server.py:173, 185: `log.with_stem(f"{log.stem}-{suffix}")`.
        assert_eq!(first.log, Some(PathBuf::from("/var/log/basalt/model-gpu-5.log")));
        assert_eq!(first.items.last().unwrap(), "pool replica gpu-5");
        assert_eq!(first.start_lines, vec!["note five"]);
        assert_eq!(first.devices, json!(["5"]));
        assert_eq!(first.gpu_smi, vec![5]);
        assert_eq!(first.share, format!("pool-{}-abc123def456", std::process::id()));
        let second = &specs[1];
        // server.py:171: a card without an smi number is named by its visible index — the tag
        // and the log stem both carry it (server.py:185, :188).
        assert_eq!(second.items.last().unwrap(), "pool replica gpu-2");
        assert_eq!(
            second.log,
            Some(PathBuf::from("/var/log/basalt/model-gpu-2.log"))
        );
        assert!(second
            .args
            .windows(2)
            .any(|w| w[0] == "--max-running" && w[1] == "3"));
        assert_eq!(second.start_lines, Vec::<String>::new());
        assert_eq!(second.gpu_smi, vec![-1]);
        assert_eq!(second.share, first.share, "one pool, one share token");
    }

    #[test]
    fn replica_configs_keeps_the_shared_slot_count_without_a_card_list() {
        let plans = vec![json!({
            "cards": [ { "smi": 0, "token": "GPU-A", "visible": 0 } ],
            "devices": ["0"],
        })];
        let args: Vec<String> = ["--max-running", "8"].iter().map(|s| s.to_string()).collect();
        let base = ReplicaBase {
            plans: &plans,
            args: &args,
            items: &[],
            log: None,
            max_running_cards: None,
        };
        let specs = replica_configs(&base, "n").unwrap();
        assert_eq!(
            specs[0].args,
            vec!["--max-running", "8", "--gpu", "0"],
            "no per-card list: the shared count stays, only --gpu 0 is added"
        );
        assert_eq!(specs[0].log, None);
    }

    #[test]
    fn replica_configs_appends_a_missing_slot_count() {
        // server.py:177-179: no `--max-running` in the words — the card's count is appended.
        let plans = vec![json!({
            "cards": [ { "smi": 1, "token": "GPU-B", "visible": 1 } ],
            "devices": ["1"],
        })];
        let args: Vec<String> = ["--serve"].iter().map(|s| s.to_string()).collect();
        let cards = [4i64];
        let base = ReplicaBase {
            plans: &plans,
            args: &args,
            items: &[],
            log: None,
            max_running_cards: Some(&cards),
        };
        let specs = replica_configs(&base, "n").unwrap();
        assert_eq!(specs[0].args, vec!["--serve", "--gpu", "0", "--max-running", "4"]);
    }

    #[test]
    fn replica_configs_replaces_the_first_max_running() {
        // Python's `args.index("--max-running")` reads the FIRST occurrence (server.py:176).
        let plans = vec![json!({
            "cards": [ { "smi": 0, "token": "A", "visible": 0 } ],
            "devices": ["0"],
        })];
        let args: Vec<String> = ["--max-running", "8", "--max-running", "9"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let cards = [5i64];
        let base = ReplicaBase {
            plans: &plans,
            args: &args,
            items: &[],
            log: None,
            max_running_cards: Some(&cards),
        };
        let specs = replica_configs(&base, "n").unwrap();
        assert_eq!(
            specs[0].args,
            vec!["--max-running", "5", "--max-running", "9", "--gpu", "0"]
        );
    }

    #[test]
    fn replica_configs_without_plans_yields_no_specs() {
        // Python's `if "pool_plans" not in cfg: return [cfg]` (server.py:164-165) is the caller's
        // plain single-engine path; here an empty plans slice yields no specs.
        let args: Vec<String> = vec!["--serve".to_string()];
        let base = ReplicaBase {
            plans: &[],
            args: &args,
            items: &[],
            log: None,
            max_running_cards: None,
        };
        assert!(replica_configs(&base, "n").unwrap().is_empty());
    }

    #[test]
    fn strip_gpu_flags_removes_all_three_gpu_pairs() {
        // Python's check_model adds --gpu, --gpu-mode and --gpu-share to cfg["args"] only
        // outside a pool (server.py:286-290); a pool's base words carry none of them, and the
        // engine's serve mode rejects --gpu-mode pool (it expects peer, split or tensor).
        let args: Vec<String> = [
            "--model",
            "/m",
            "--gpu",
            "all",
            "--gpu-mode",
            "pool",
            "--gpu-share",
            "2",
            "--serve",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        assert_eq!(
            strip_gpu_flags(&args),
            vec!["--model", "/m", "--serve"]
        );
        // Words without the pairs are untouched.
        let plain: Vec<String> = ["--model", "/m", "--serve"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert_eq!(strip_gpu_flags(&plain), plain);
    }

    #[test]
    fn share_token_and_nonce_match_python() {
        // server.py:166: `f"pool-{os.getpid()}-{secrets.token_hex(6)}"`.
        assert_eq!(share_token(42, "abc123def456"), "pool-42-abc123def456");
        let nonce = random_nonce();
        assert_eq!(nonce.len(), 12);
        assert!(nonce.chars().all(|c| c.is_ascii_hexdigit()), "{nonce}");
        assert_ne!(nonce, random_nonce(), "six random bytes differ");
    }
}