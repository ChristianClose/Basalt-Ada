#!/usr/bin/env python3
"""Engine x expert-profile 2x2 — is the v0.11.0 int8 regression the engine or the profile?

The sweep's A2 (210.2 tok/s median) warm-started from the user's tuned
expert profile (sha cc078eae, prof_A2.prof); F (174.8) warm-started from a
DIFFERENT snapshot (sha 6b2e983a, prof_F.prof — saved by the post-E restore
server at 23:59). The engine places the file at expert-profile-save on
start (data/flags.toml: "a start with P already there places that profile
instead of the engine's"). The profile is a ranked (layer, expert) list and
74% of the ranking differs between the two snapshots, so the two runs may
not have measured the same expert placement at all.

This measures the engine x profile 2x2 under identical conditions (sweep's
request shape via run_ab.chat, settle gate, fresh profile copy per variant —
the earlier isolate_stack.py chained profiles across variants, fixed here):

    1 old engine+serve, profile cc078eae   (reproduce A2's 210.2)
    2 new engine+serve, profile 6b2e983a   (reproduce F's 174.8)
    3 old engine+serve, profile 6b2e983a   (profile effect on the old stack)
    4 new engine+serve, profile cc078eae   (profile effect on the new stack)
    5 old engine+serve, profile b0462b00   (the user's CURRENT qwen4-4080.prof)

If the engine gap vanishes at a fixed profile, the "-17%" was a profile
artifact, not an engine regression. If it persists, the profile is innocent
and the engine/serve stack owns it.

Results append to ab/results/isolate_profile.txt; per-variant server logs
land in ab/results/variant_*.log. The user's original server is restored
at the end either way.

Usage:  python3 ab/isolate_profile.py
"""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_ab  # noqa: E402
import bench_engines  # noqa: E402
import isolate_stack  # noqa: E402
from run_ab import (AB, RESULTS, INSTALLED, REPO, ORIG_CONFIG,  # noqa: E402
                    log, stop_server, wait_ready)

N_REQUESTS = 12           # more samples than isolate_stack (8): the profile
                          # effect (~25%) is far above noise, but a possible
                          # residual engine effect (~3%) is not
MAX_TOKENS = 4000         # the sweep's code-task cap

PROF_A2 = AB / "prof_A2.prof"   # cc078eae — the snapshot A2 (210.2) loaded
PROF_F = AB / "prof_F.prof"     # 6b2e983a — the snapshot F (174.8) loaded
PROF_NOW = None                 # set in main(): the user's current profile


def _stack(engine, cfg):
    if engine == "new":
        return ([str(REPO / "bin/basalt"), "serve", "--config", str(cfg),
                 "--python", str(REPO / ".venv/bin/python")], str(REPO))
    return ([str(INSTALLED / ".venv/bin/python"), "-m", "serve.server",
             "--engine-bin", str(INSTALLED / "bin/basalt"),
             "--config", str(cfg)], str(INSTALLED))


def variant_config(name, prof_src):
    """Path-resolved config whose expert-profile-save is a working file
    pre-copied FRESH from prof_src (no chaining between variants)."""
    cfg = run_ab.effective_config(name, AB / "config_a.json")
    c = json.loads(cfg.read_text())
    work = AB / f".prof_{name}.prof"
    shutil.copy(prof_src, work)
    c["models"][0]["expert-profile-save"] = str(work)
    cfg.write_text(json.dumps(c, indent=2) + "\n")
    bench_engines.PACK = c["models"][0]["model"]   # settle's cache drop target
    return cfg


def main():
    global PROF_NOW
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "isolate_profile.txt"

    # the user's current profile = whatever their live server saves to
    cand = INSTALLED / "qwen4-4080.prof"
    PROF_NOW = cand if cand.exists() else None

    # same request material as isolate_stack: distinct short-task prompts
    tasks = json.loads((AB / "tasks" / "tasks.json").read_text())["tasks"]
    seen = []
    for t in tasks:
        if t["type"] != "longctx" and t["prompt"] not in seen:
            seen.append(t["prompt"])
    isolate_stack.PROMPTS = seen[:8]
    isolate_stack.N_REQUESTS = N_REQUESTS
    isolate_stack.MAX_TOKENS = MAX_TOKENS
    if len(isolate_stack.PROMPTS) < 8:
        raise SystemExit("not enough distinct short prompts in tasks.json")

    for src, tag in ((PROF_A2, "cc078eae"), (PROF_F, "6b2e983a")):
        if not src.exists():
            raise SystemExit(f"missing profile snapshot {src}")

    variants = [
        ("old+old_profA2", "old", PROF_A2),
        ("new+new_profF", "new", PROF_F),
        ("old+old_profF", "old", PROF_F),
        ("new+new_profA2", "new", PROF_A2),
    ]
    if PROF_NOW:
        variants.append(("old+old_profNOW", "old", PROF_NOW))

    log("stopping the live server (it is restored at the end) ...")
    stop_server(None)
    with open(out, "a") as f:
        f.write(f"\n##### isolate_profile {time.strftime('%Y-%m-%d %H:%M:%S')} "
                f"({N_REQUESTS} requests/variant) #####\n")
    try:
        for tag, engine, prof_src in variants:
            cfg = variant_config(tag, prof_src)
            cmd, cwd = _stack(engine, cfg)
            log(f"variant {tag}: profile {prof_src.name} "
                f"({prof_src.stat().st_size} bytes)")
            isolate_stack.run_variant(tag, cmd, cwd, out)
    finally:
        log("restoring the original server ...")
        stop_server(None)
        bench_engines.settle_for_load("restore")
        cmd, cwd = run_ab.stack_cmd("restored", ORIG_CONFIG, "old")
        logf = open(RESULTS / "server_restored.log", "a")
        logf.write(f"\n[isolate_profile restore {time.strftime('%Y-%m-%d %H:%M:%S')}]"
                   f"\ncmd: {cmd}\ncwd: {cwd}\n\n")
        proc = subprocess.Popen(cmd, cwd=cwd, stdout=logf,
                                stderr=subprocess.STDOUT, start_new_session=True)
        ok = wait_ready(300, proc)
        log(f"original server restored: {'ok' if ok else 'FAILED'}")
        with open(out, "a") as f:
            f.write(f"restore: {'ok' if ok else 'FAILED'}\n")


if __name__ == "__main__":
    main()