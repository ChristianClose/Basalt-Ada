#!/usr/bin/env python3
"""Bench the installed (v0.10.0) and the repo (v0.11.0) engines on one config.

basalt-bench talks to the engine directly, so a decode-rate gap between the
two here is the engine's — not the Python server's. Used to root-cause the
int8 regression the A/B sweep measured (config F vs A2: 174.8 vs 210.2
tok/s) without the server stack in the loop.

Stops the live server for the duration and restores it at the end (try/
finally). Results append to ab/results/bench_engines.txt.

Usage:  python3 ab/bench_engines.py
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
from run_ab import (AB, RESULTS, INSTALLED, REPO, ORIG_CONFIG, ORIG_PROF,  # noqa: E402
                    log, stop_server, stack_cmd, wait_ready, wait_mem_freed)

FIXTURES = "conv,struct,prose"
PREFILL = "16384"
SEED = "42"
REPS = "2"          # first repetition is the cold one; the table shows mean +- stddev


def main():
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "bench_engines.txt"

    # One shared, path-resolved config for both engines (int8 + spec 4).
    cfg = run_ab._resolve_paths(json.loads((AB / "config_a.json").read_text()))
    cfg["models"][0]["expert-profile-save"] = str(AB / "prof_bench.prof")
    cfg_path = AB / ".bench.resolved.json"
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")
    if ORIG_PROF.exists():
        shutil.copy(ORIG_PROF, AB / "prof_bench.prof")

    engines = [("v0.10.0", INSTALLED / "bin/basalt-bench"),
               ("v0.11.0", REPO / "bin/basalt-bench")]

    log("stopping the live server (it is restored at the end) ...")
    stop_server(None)
    try:
        for tag, bench_bin in engines:
            if not bench_bin.exists():
                log(f"{tag}: {bench_bin} missing — skipped")
                continue
            if not wait_mem_freed(timeout=240):
                log(f"{tag}: RAM did not recover — skipped")
                continue
            log(f"=== bench {tag}: {bench_bin} (fixtures {FIXTURES}, "
                f"prefill {PREFILL}, seed {SEED}, reps {REPS}) ===")
            t0 = time.time()
            p = subprocess.run(
                [str(bench_bin), "--config", str(cfg_path),
                 "-t", FIXTURES, "-p", PREFILL, "--seed", SEED, "-r", REPS],
                capture_output=True, text=True, cwd=str(bench_bin.parent.parent))
            dt = time.time() - t0
            with open(out, "a") as f:
                f.write(f"\n===== {tag}  rc={p.returncode}  {dt:.0f}s  "
                        f"{time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
                f.write(p.stdout)
                if p.stderr:
                    f.write("\n[stderr]\n" + p.stderr)
            log(f"{tag}: rc {p.returncode} in {dt:.0f}s -> {out.name}")
    finally:
        log("restoring the original server ...")
        stop_server(None)
        wait_mem_freed(timeout=240)
        cmd, cwd = stack_cmd("restored", ORIG_CONFIG, "old")
        logf = open(RESULTS / "server_restored.log", "a")
        logf.write(f"\n[bench restore {time.strftime('%Y-%m-%d %H:%M:%S')}]\n"
                   f"cmd: {cmd}\ncwd: {cwd}\n\n")
        proc = subprocess.Popen(cmd, cwd=cwd, stdout=logf,
                                stderr=subprocess.STDOUT, start_new_session=True)
        ok = wait_ready(300, proc)
        log(f"original server restored: {'ok' if ok else 'FAILED'}")
        with open(out, "a") as f:
            f.write(f"\nrestore: {'ok' if ok else 'FAILED'}\n")


if __name__ == "__main__":
    main()