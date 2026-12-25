#!/usr/bin/env python3
"""Attribute the v0.11.0 int8 decode regression: engine vs Python server stack.

The engine-only bench (ab/bench_engines.py) showed v0.11.0 is ~3% slower
standalone (conv 186->179, prose 171->166, struct flat), but the full-server
A/B sweep measured -17% (A2 210.2 vs F 174.8 tok/s medians). The two stacks
differ in TWO ways at once — the engine build AND the serve/ tree — so this
script measures all four engine x serve combinations under identical
conditions with identical prompts:

    old-serve + old-engine   (the sweep's A2 topology:  210.2 tok/s)
    old-serve + new-engine
    new-serve + old-engine
    new-serve + new-engine   (the sweep's F topology:   174.8 tok/s)

Whichever swap reproduces the drop names the culprit. Each variant: settle
(memory gate + pack-cache drop), start, warm up, send N_REQUESTS requests in
the sweep's exact shape (run_ab.chat: streamed, reasoning_effort high,
temperature 0, distinct task prompts, 4000-token cap), parse the server log's
tg= done lines (engine ground truth), stop. The user's original server is
restored at the end either way.

NOTE: the first attempt at this script used buffered responses with the
server-default reasoning; all four stacks measured flat at ~148 tok/s — the
-17% lives on the streamed/reasoning path, so the requests must go through
run_ab.chat to reproduce the sweep's conditions.

Results append to ab/results/isolate_stack.txt; per-variant server logs land
in ab/results/variant_*.log.

Usage:  python3 ab/isolate_stack.py
"""
import json
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_ab  # noqa: E402
import bench_engines  # noqa: E402
from run_ab import (AB, RESULTS, INSTALLED, REPO, ORIG_CONFIG, ORIG_PROF,  # noqa: E402
                    log, stop_server, wait_ready)

N_REQUESTS = 8
MAX_TOKENS = 4000       # the sweep's code-task cap
PROMPTS = []            # distinct short-task prompts, set in main()
_prompt_i = 0


def _next_prompt():
    global _prompt_i
    p = PROMPTS[_prompt_i % len(PROMPTS)]
    _prompt_i += 1
    return p


def chat_once():
    """One request in the sweep's exact shape: run_ab.chat streams, sends
    reasoning_effort high and temperature 0.

    The first isolation attempt (buffered response, server-default reasoning)
    measured all four stacks flat at ~148 tok/s — the -17% only shows up on
    the streamed/reasoning path the A/B sweep actually measured.
    """
    return run_ab.chat(_next_prompt(), MAX_TOKENS)


def parse_rates(log_path):
    txt = Path(log_path).read_text(errors="replace")
    # completed-request lines only: "tg=<n> <rate>t/s" (live progress lines
    # carry "tg=<n>/<m>" and never match).
    return [float(x) for x in re.findall(r"tg=\d+ ([\d.]+)t/s", txt)]


def run_variant(tag, cmd, cwd, out):
    log(f"=== variant {tag} ===")
    safe = tag.replace("+", "_").replace(" ", "_")
    vlog = RESULTS / f"variant_{safe}.log"
    if not bench_engines.settle_for_load(tag):
        with open(out, "a") as f:
            f.write(f"\n===== {tag}: RAM did not recover — skipped =====\n")
        return
    logf = open(vlog, "w")
    proc = subprocess.Popen(cmd, cwd=str(cwd), stdout=logf,
                            stderr=subprocess.STDOUT, start_new_session=True)
    try:
        if not wait_ready(300, proc):
            why = (f"process exited rc {proc.returncode}" if proc.poll() is not None
                   else "not ready in 300s")
            log(f"{tag}: startup failed ({why}) — see {vlog.name}")
            with open(out, "a") as f:
                f.write(f"\n===== {tag}: STARTUP FAILED ({why}) =====\n"
                        f"cmd: {cmd}\ncwd: {cwd}\n")
            return
        try:
            chat_once()          # warm-up (spec section 2)
        except Exception as e:
            log(f"  warm-up failed: {e!r}")
        t0 = time.time()
        for i in range(N_REQUESTS):
            try:
                chat_once()
            except Exception as e:
                log(f"  request {i} failed: {e!r}")
        dt = time.time() - t0
        rates = parse_rates(vlog)
        med = statistics.median(rates) if rates else None
        with open(out, "a") as f:
            f.write(f"\n===== {tag} =====\ncmd: {cmd}\ncwd: {cwd}\n")
            if med is not None:
                f.write(f"{N_REQUESTS} requests in {dt:.0f}s; {len(rates)} done "
                        f"lines; median {med:.1f} tok/s\nrates: "
                        f"{['%.1f' % r for r in rates]}\n")
            else:
                f.write(f"{N_REQUESTS} requests in {dt:.0f}s; NO done lines\n")
        log(f"{tag}: median {round(med, 1) if med else '?'} tok/s "
            f"({len(rates)} done lines, {dt:.0f}s)")
    finally:
        stop_server(proc)
        logf.close()


def main():
    global PROMPTS
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "isolate_stack.txt"

    # The sweep's request material: distinct short-task prompts (the -17% was
    # uniform across task types, so short prompts carry the signal; longctx
    # prefill would only add ~25 s per request).
    tasks = json.loads((AB / "tasks" / "tasks.json").read_text())["tasks"]
    seen = []
    for t in tasks:
        if t["type"] != "longctx" and t["prompt"] not in seen:
            seen.append(t["prompt"])
    PROMPTS = seen[:N_REQUESTS]
    if len(PROMPTS) < N_REQUESTS:
        raise SystemExit(f"only {len(PROMPTS)} distinct short prompts in tasks.json")

    # One shared, path-resolved config (int8 + spec 4) for every variant.
    cfg = run_ab.effective_config("ISO", AB / "config_a.json")
    c = json.loads(cfg.read_text())
    bench_engines.PACK = c["models"][0]["model"]   # for settle's cache drop
    c["models"][0]["expert-profile-save"] = str(AB / "prof_iso.prof")
    cfg.write_text(json.dumps(c, indent=2) + "\n")
    if ORIG_PROF.exists():
        shutil.copy(ORIG_PROF, AB / "prof_iso.prof")

    py_old = str(INSTALLED / ".venv/bin/python")
    py_new = str(REPO / ".venv/bin/python")
    eng_old = str(INSTALLED / "bin/basalt")
    eng_new = str(REPO / "bin/basalt")

    log("stopping the live server (it is restored at the end) ...")
    stop_server(None)
    try:
        run_variant("old-serve+old-engine",
                    [py_old, "-m", "serve.server", "--engine-bin", eng_old,
                     "--config", str(cfg)], INSTALLED, out)
        run_variant("old-serve+new-engine",
                    [py_old, "-m", "serve.server", "--engine-bin", eng_new,
                     "--config", str(cfg)], INSTALLED, out)
        run_variant("new-serve+old-engine",
                    [py_new, "-m", "serve.server", "--engine-bin", eng_old,
                     "--config", str(cfg)], REPO, out)
        run_variant("new-serve+new-engine",
                    [eng_new, "serve", "--config", str(cfg), "--python", py_new],
                    REPO, out)
    finally:
        log("restoring the original server ...")
        stop_server(None)
        bench_engines.settle_for_load("restore")
        cmd, cwd = run_ab.stack_cmd("restored", ORIG_CONFIG, "old")
        logf = open(RESULTS / "server_restored.log", "a")
        logf.write(f"\n[isolate restore {time.strftime('%Y-%m-%d %H:%M:%S')}]"
                   f"\ncmd: {cmd}\ncwd: {cwd}\n\n")
        proc = subprocess.Popen(cmd, cwd=cwd, stdout=logf,
                                stderr=subprocess.STDOUT, start_new_session=True)
        ok = wait_ready(300, proc)
        log(f"original server restored: {'ok' if ok else 'FAILED'}")
        with open(out, "a") as f:
            f.write(f"\nrestore: {'ok' if ok else 'FAILED'}\n")


if __name__ == "__main__":
    main()