# ab/ — A/B performance tuning harness

Measures server-config changes against the live Qwen4-35B-A3B server
(RTX 4080 SUPER 16 GB, 32 GiB RAM) per the tuning spec
(`~/Downloads/basalt-ada-4080-tuning.md`): 20 tasks x 3 runs per config,
temperature 0, `reasoning_effort: high`, scored **by code only** in throwaway
subprocess folders — never by the model under test.

## Layout
- `run_ab.py` — full A/B/D/E/F runner. Takes over port 8080 and restores the
  original server on every exit path (per-config `finally` + a top-level
  `BaseException` guard).
- `run_f.py` — single-config mini-runner for the int8 x v0.11.0-engine cell.
- `bench_engines.py` — engine-only decode benchmark (basalt-bench, no server);
  isolates the engine from the Python server stack.
- `tasks/tasks.json`, `tasks/checkers.py` — task set and code-based scorers.
- `config_a.json` / `config_b.json` — base configs. They carry **bare file
  names only** (no machine paths); the harness resolves model/profile paths at
  runtime (see `BASALT_RELEASE_DIR` below).
- `results/` — `summary.md`, per-config results, server logs, raw answers.
- `inventory.txt` — hardware/driver inventory at study time.

## Running
The installed release must be a **sibling** of this repo
(`../basalt-v0.10.0-ada.1-linux-x64`), or point the harness at it:

    export BASALT_RELEASE_DIR=/path/to/basalt-v0.10.0-ada.1-linux-x64

Heavy sweeps are run by the user, not the agent: the agent's own model calls
route through the server under test, which both contaminates the measured log
and OOMs the next engine start (the engine needs ~18–20 GiB free to load its
RAM expert copy; `wait_mem_freed` now gates on that).

    nohup python3 ab/run_ab.py >> ab/results/run.log 2>&1 &
    nohup python3 ab/run_f.py  >> ab/results/run_f.log 2>&1 &

Cross-config decisions use the **engine's** ground-truth rate (median of the
server's `tg=...t/s` done-lines), not the harness's client-side tok/s — the
client-side number counts thinking tokens against answer time and mis-ranked
configs in the first full run.

## Result (2026-12-24/25 — details in results/summary.md)

| config | kv | spec | engine | passes | server median tok/s |
|---|---|---|---|---|---|
| A/A2 | int8 | 4 | v0.10.0 | 119/120 | **210.2** ← keep |
| B/B2 | int8 | 8 | v0.10.0 | 117/120 | ~170 |
| D | k8v4 | 4 | v0.10.0 | 60/60 | 169.7 |
| E | k8v4 | 4 | v0.11.0 | 60/60 | 203.2 |
| F | int8 | 4 | v0.11.0 | 58/60 | 174.8 |

Verdict: **keep int8 + spec 4 + the v0.10.0 release engine.** The v0.11.0
engine helps k8v4 (+20%) but regresses int8 (−17%) — kv mode and engine
version interact; spec 8 never pays for itself (the model drafts ~2.6 tokens
regardless of the budget).