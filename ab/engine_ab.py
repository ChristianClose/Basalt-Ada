#!/usr/bin/env python3
"""Adjacent int8 engine A/B at full protocol, fixed profile — the clean
measurement the sweep never made.

The sweep's A2 (210.2, old engine) vs F (174.8, new engine) was confounded
three ways at once:
  * the engine build differed,
  * the profile-load state differed (A2 warm-started from a profile the
    previous run had learned; F cold-started from the engine's bundled
    generic profile — see the case-mismatch bug this script's companion fix
    addresses), and
  * the two ran 55 minutes apart on a machine whose state drifts (the same
    stack measured 166.5 and 198.0 eleven minutes apart at the 12-request
    scale; GPU clocks pinned at 2775 MHz the whole time — no throttling).

This runs the int8+spec4 config on BOTH engines back-to-back at full protocol
(60 tasks x 3 runs, scored), each warm-starting from its OWN working copy of
the SAME tuned profile (the user's qwen4-4080.prof), so the engine/serve stack
is the only variable. ~25 minutes; takes over port 8080, restores at the end.

Usage:  python3 ab/engine_ab.py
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
from run_ab import (AB, RESULTS, ORIG_CONFIG, ORIG_PROF, run_config, rate,  # noqa: E402
                    log, stop_server, stack_cmd, wait_ready)


def main():
    RESULTS.mkdir(exist_ok=True)
    spec = json.loads((HERE / "tasks" / "tasks.json").read_text())
    tasks = spec["tasks"]
    prompts = {t["id"]: run_ab.checkers.build_longctx_prompt(t)
               for t in tasks if t["type"] == "longctx"}

    if not ORIG_PROF.exists():
        raise SystemExit(f"tuned profile missing: {ORIG_PROF}")

    log("stopping the currently running server (it will be restored at the end) ...")
    stop_server(None)

    results = {}
    for name, prof_name, engine in (("EABOLD", "eab_old", "old"),
                                    ("EABNEW", "eab_new", "new")):
        cfg = run_ab.derive_config(AB / "config_a.json",
                                   AB / f"config_{name}.json", prof_name)
        # place the SAME tuned profile for both engines (own working copy each;
        # run_config pre-copies it to this path as well — explicit here so the
        # "identical placement" intent is visible).
        shutil.copy(ORIG_PROF, AB / f"prof_{prof_name}.prof")
        results[name] = run_config(name, cfg, engine, tasks, prompts)

    o, n = results["EABOLD"], results["EABNEW"]
    ro, rn = rate(o), rate(n)
    lines = [
        f"EABOLD (int8+v0.10.0, tuned profile): {o.get('passes')}/{o.get('total_runs')} "
        f"passes, server median {ro} tok/s",
        f"EABNEW (int8+v0.11.0, tuned profile): {n.get('passes')}/{n.get('total_runs')} "
        f"passes, server median {rn} tok/s",
    ]
    log(lines[0])
    log(lines[1])
    if ro and rn:
        delta = 100 * (rn - ro) / ro
        verdict = ("ENGINE REGRESSION REAL (v0.11.0 slower at fixed profile/state)"
                   if delta < -8 else
                   "NO ENGINE REGRESSION (v0.11.0 ~= v0.10.0 at fixed profile/state)"
                   if delta <= 8 else
                   "v0.11.0 FASTER at fixed profile/state")
        lines.append(f"delta {delta:+.1f}%")
        lines.append(verdict)
        log(f"delta {delta:+.1f}%  ->  {verdict}")
    else:
        lines.append("delta: unavailable (a config failed to start)")
    (RESULTS / "engine_ab.txt").write_text("\n".join(lines) + "\n")

    log("restoring the original server ...")
    stop_server(None)
    cmd, cwd = stack_cmd("restored", ORIG_CONFIG, "old")
    logf = open(RESULTS / "server_restored.log", "a")
    logf.write(f"\n[engine_ab restore {time.strftime('%Y-%m-%d %H:%M:%S')}]"
               f"\ncmd: {cmd}\ncwd: {cwd}\n\n")
    proc = subprocess.Popen(cmd, cwd=cwd, stdout=logf, stderr=subprocess.STDOUT,
                            start_new_session=True)
    ok = wait_ready(300, proc)
    log(f"original server restored: {'ok' if ok else 'FAILED'}")
    (RESULTS / "engine_ab_done.flag").write_text(
        f"finished {time.strftime('%Y-%m-%d %H:%M:%S')}; "
        f"restored={'ok' if ok else 'FAILED'}\n")


if __name__ == "__main__":
    main()