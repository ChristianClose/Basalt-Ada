#!/usr/bin/env python3
"""Re-measure the A2 variant (old engine+serve, profile cc078eae) while
watching GPU clocks/temperature/power and system load every second.

Purpose: the sweep's A2 measured 202-211 tok/s on the top_k prompt (cold),
but the identical stack+profile+prompt measured 161.7 in isolate_profile
(~1.5 h later, after 2+ h of continuous engine loads). The only variable
left is machine state — most likely GPU clocks under sustained load (the
A2 run happened with a cool GPU; everything after ~00:44 ran on a GPU that
had been under continuous load for hours). This script settles it:

  - polls nvidia-smi (gr/sm/mem clocks, temp, power, util) + loadavg 1 Hz
  - runs ONE old+old_profA2 variant (12 requests, sweep's request shape)
  - reports: median rate, and the clock/temp/power/load trace over the
    request phase, plus the first-vs-second-half rate split (a throttling
    signature would show rates decaying as the GPU heats)

Usage:  python3 ab/watch_a2.py
"""
import json
import re
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_ab  # noqa: E402
import bench_engines  # noqa: E402
import isolate_stack  # noqa: E402
import isolate_profile  # noqa: E402
from run_ab import AB, RESULTS, log  # noqa: E402

TRACE = []          # (t, gr, sm, mem, temp, power, util, load1)
_stop = threading.Event()
Q = ("clocks.gr,clocks.sm,clocks.mem,temperature.gpu,power.draw,"
     "utilization.gpu")


def poll():
    while not _stop.is_set():
        t = time.time()
        try:
            out = subprocess.run(
                ["nvidia-smi", f"--query-gpu={Q}", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5).stdout.strip()
            gr, sm, mem, temp, pw, util = [float(x) for x in out.split(",")]
        except Exception:
            gr = sm = mem = temp = pw = util = -1.0
        try:
            load1 = float(Path("/proc/loadavg").read_text().split()[0])
        except Exception:
            load1 = -1.0
        TRACE.append((t, gr, sm, mem, temp, pw, util, load1))
        _stop.wait(1.0)


def main():
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "watch_a2.txt"

    tasks = json.loads((AB / "tasks" / "tasks.json").read_text())["tasks"]
    seen = []
    for t in tasks:
        if t["type"] != "longctx" and t["prompt"] not in seen:
            seen.append(t["prompt"])
    isolate_stack.PROMPTS = seen[:8]
    isolate_stack.N_REQUESTS = 12
    isolate_stack.MAX_TOKENS = 4000

    log("stopping the live server ...")
    run_ab.stop_server(None)

    th = threading.Thread(target=poll, daemon=True)
    th.start()
    t_start = time.time()
    try:
        cfg = isolate_profile.variant_config("WATCHA2", isolate_profile.PROF_A2)
        cmd, cwd = isolate_profile._stack("old", cfg)
        isolate_stack.run_variant("watch+old_profA2", cmd, cwd, out)
    finally:
        t_end = time.time()
        _stop.set()
        th.join(timeout=5)
        log("restoring the original server ...")
        bench_engines.settle_for_load("restore")
        rc, rcwd = run_ab.stack_cmd("restored", run_ab.ORIG_CONFIG, "old")
        logf = open(RESULTS / "server_restored.log", "a")
        logf.write(f"\n[watch_a2 restore {time.strftime('%Y-%m-%d %H:%M:%S')}]\n")
        p = subprocess.Popen(rc, cwd=rcwd, stdout=logf,
                             stderr=subprocess.STDOUT, start_new_session=True)
        ok = run_ab.wait_ready(300, p)
        log(f"original server restored: {'ok' if ok else 'FAILED'}")

    # ---- analyse the trace over the measurement window ----
    win = [r for r in TRACE if t_start + 40 <= r[0] <= t_end]   # skip settle+startup
    with open(out, "a") as f:
        f.write(f"\n##### watch_a2 {time.strftime('%Y-%m-%d %H:%M:%S')} "
                f"window={len(win)}s #####\n")
        if not win:
            f.write("no trace samples in window\n")
            return
        for i, name in enumerate(("gr", "sm", "mem", "temp", "power", "util", "load1")):
            vals = [r[i + 1] for r in win]
            f.write(f"{name:6s} min {min(vals):8.1f}  med {statistics.median(vals):8.1f}"
                    f"  max {max(vals):8.1f}\n")
        # rate decay: first vs second half of the request phase
        rates = isolate_stack.parse_rates(RESULTS / "variant_watch_old_profA2.log")
        if len(rates) >= 6:
            h = len(rates) // 2
            f.write(f"\nrates first half  med {statistics.median(rates[:h]):.1f}\n")
            f.write(f"rates second half  med {statistics.median(rates[h:]):.1f}\n")
            f.write(f"rates all          med {statistics.median(rates):.1f}  "
                    f"min {min(rates):.1f} max {max(rates):.1f}\n")
    log("analysis written to ab/results/watch_a2.txt")


if __name__ == "__main__":
    main()