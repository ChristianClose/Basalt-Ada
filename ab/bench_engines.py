#!/usr/bin/env python3
"""Bench the installed (v0.10.0) and the repo (v0.11.0) engines on one config.

basalt-bench talks to the engine directly, so a decode-rate gap between the
two here is the engine's — not the Python server's. Used to root-cause the
int8 regression the A/B sweep measured (config F vs A2: 174.8 vs 210.2
tok/s) without the server stack in the loop.

Stops the live server for the duration and restores it at the end (try/
finally). Results append to ab/results/bench_engines.txt.

The model pack (35.5 GiB) is LARGER than this machine's RAM (32 GiB): every
load fills the page cache with it, and the engine's mid-load free-memory
check fails (~900 MiB "free") if the previous process's memory and that cache
have not been reclaimed yet. settle_for_load() drops the pack's cache and
waits for MemFree AND MemAvailable to recover before each load, and each
bench gets one retry.

Usage:  python3 ab/bench_engines.py
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_ab  # noqa: E402
from run_ab import (AB, RESULTS, INSTALLED, REPO, ORIG_CONFIG, ORIG_PROF,  # noqa: E402
                    log, stop_server, stack_cmd, wait_ready)

FIXTURES = "conv,struct,prose"
PREFILL = "16384"
SEED = "42"
REPS = "2"          # first repetition is the cold one; the table shows mean +- stddev

PACK = None         # resolved model pack path, set in main()


def _mem():
    mem = {}
    try:
        for line in open("/proc/meminfo"):
            k = line.split(":")[0]
            if k in ("MemAvailable", "MemFree", "Shmem", "SwapFree"):
                mem[k] = int(line.split()[1]) / 1048576  # GiB
    except OSError:
        pass
    return mem


def _drop_pack_cache():
    """Drop the model pack's page cache (clean pages; no root needed)."""
    if not PACK or not Path(PACK).exists():
        return
    try:
        fd = os.open(PACK, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError:
        pass


def settle_for_load(tag, timeout=240):
    """Wait until the machine can host an engine load: no engine running,
    pack cache dropped, MemFree >= 14 GiB and MemAvailable >= 18 GiB."""
    t0 = time.time()
    last = 0.0
    mem = {}
    engines = "?"
    while time.time() - t0 < timeout:
        engines = subprocess.run(["pgrep", "-cf", "bin/basalt"],
                                 capture_output=True, text=True).stdout.strip()
        _drop_pack_cache()
        mem = _mem()
        if (engines == "0" and mem.get("MemFree", 0) >= 14
                and mem.get("MemAvailable", 0) >= 18):
            log(f"  settle {tag}: MemFree {mem.get('MemFree', 0):.1f} GiB, "
                f"MemAvailable {mem.get('MemAvailable', 0):.1f} GiB — ready")
            return True
        if time.time() - last >= 15:
            last = time.time()
            log(f"  settle {tag}: engines={engines} "
                f"MemFree={mem.get('MemFree', 0):.1f} "
                f"MemAvailable={mem.get('MemAvailable', 0):.1f} GiB — waiting")
        time.sleep(3)
    log(f"  settle {tag}: giving up after {timeout}s (engines={engines}, "
        f"MemFree={mem.get('MemFree', 0):.1f}, "
        f"MemAvailable={mem.get('MemAvailable', 0):.1f} GiB)")
    return False


def main():
    global PACK
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "bench_engines.txt"

    # One shared, path-resolved config for both engines (int8 + spec 4).
    cfg = run_ab._resolve_paths(json.loads((AB / "config_a.json").read_text()))
    PACK = cfg["models"][0]["model"]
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
            for attempt in (1, 2):
                if not settle_for_load(f"{tag}#{attempt}"):
                    log(f"{tag}: RAM did not recover — skipped")
                    break
                log(f"=== bench {tag}: {bench_bin} (fixtures {FIXTURES}, "
                    f"prefill {PREFILL}, seed {SEED}, reps {REPS}) ===")
                t0 = time.time()
                p = subprocess.run(
                    [str(bench_bin), "--config", str(cfg_path),
                     "-t", FIXTURES, "-p", PREFILL, "--seed", SEED, "-r", REPS],
                    capture_output=True, text=True, cwd=str(bench_bin.parent.parent))
                dt = time.time() - t0
                with open(out, "a") as f:
                    f.write(f"\n===== {tag}  attempt {attempt}  rc={p.returncode}"
                            f"  {dt:.0f}s  {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
                    f.write(p.stdout)
                    if p.stderr:
                        f.write("\n[stderr]\n" + p.stderr)
                log(f"{tag}: rc {p.returncode} in {dt:.0f}s -> {out.name}")
                if p.returncode == 0:
                    break
                log(f"{tag}: attempt {attempt} failed — re-settling and retrying")
    finally:
        log("restoring the original server ...")
        stop_server(None)
        settle_for_load("restore")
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