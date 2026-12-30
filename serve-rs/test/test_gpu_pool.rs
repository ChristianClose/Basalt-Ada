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
