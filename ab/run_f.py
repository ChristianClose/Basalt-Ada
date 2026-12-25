#!/usr/bin/env python3
"""F-only mini-run: the baseline A config (int8, spec 4) on the v0.11.0 engine.

Completes the kv x engine 2x2. Config E showed the v0.11.0 sm_89 kernels give
k8v4 +20% decode (169.7 -> 203.2 tok/s); int8 on the new engine is the likely
overall winner. Compares against the archived A2 result and writes f_verdict.txt.

Usage:  python3 ab/run_f.py            (takes over port 8080, restores at the end)
"""
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_ab  # noqa: E402
from run_ab import (AB, RESULTS, ORIG_CONFIG, run_config, rate, log,  # noqa: E402
                    stop_server, stack_cmd, wait_ready)


def main():
    RESULTS.mkdir(exist_ok=True)
    spec = json.loads((HERE / "tasks" / "tasks.json").read_text())
    tasks = spec["tasks"]
    prompts = {t["id"]: run_ab.checkers.build_longctx_prompt(t)
               for t in tasks if t["type"] == "longctx"}

    log("stopping the currently running server (it will be restored at the end) ...")
    stop_server(None)

    cfg_f = run_ab.derive_config(AB / "config_a.json", AB / "config_f.json", "f")
    r = run_config("F", cfg_f, "new", tasks, prompts)

    # Verdict vs the archived A2 (int8 + old engine = the current config).
    a2_path = RESULTS / "config_A2.json"
    if a2_path.exists() and r.get("startup_error") is None:
        a2 = json.loads(a2_path.read_text())
        log(f"F (int8 + v0.11.0):  {r.get('passes')}/{r.get('total_runs')} passes, "
            f"server median {rate(r)} tok/s")
        log(f"A2 (int8 + v0.10.0): {a2.get('passes')}/{a2.get('total_runs')} passes, "
            f"server median {rate(a2)} tok/s")
        adopt = (rate(r) > rate(a2)
                 and (r.get("passes") or 0) >= (a2.get("passes") or 0))
        verdict = ("ADOPT v0.11.0 engine + int8 + spec 4 (F)" if adopt
                   else "KEEP the current config (A: int8 + v0.10.0 + spec 4)")
        log(f"verdict: {verdict}")
        (RESULTS / "f_verdict.txt").write_text(verdict + "\n")
    elif r.get("startup_error"):
        log(f"F did not run: {r['startup_error']}")

    log("restoring the original server ...")
    stop_server(None)
    cmd, cwd = stack_cmd("restored", ORIG_CONFIG, "old")
    logf = open(RESULTS / "server_restored.log", "w")
    logf.write(f"cmd: {cmd}\ncwd: {cwd}\n\n")
    proc = subprocess.Popen(cmd, cwd=cwd, stdout=logf, stderr=subprocess.STDOUT,
                            start_new_session=True)
    ok = wait_ready(300, proc)
    log(f"original server restored: {'ok' if ok else 'FAILED'}")
    (RESULTS / "f_done.flag").write_text(
        f"finished {time.strftime('%Y-%m-%d %H:%M:%S')}; "
        f"restored={'ok' if ok else 'FAILED'}\n")


if __name__ == "__main__":
    main()