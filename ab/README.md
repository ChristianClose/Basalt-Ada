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
The harness baselines against the installed release, a **sibling** of this repo.
That is now the adopted **v0.11.0** install (`../basalt-v0.11.0-ada.1-linux-x64`);
the v0.10.0 install remains beside it as a fallback. To baseline against a
different release instead, point the harness at it:

    export BASALT_RELEASE_DIR=/path/to/basalt-vX.Y.Z-ada.N-linux-x64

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

The int8 "−17% v0.11.0 regression" above was a **measurement artifact**, not
the engine: A2 warm-started from a learned expert profile while F cold-started
from the bundled one (a harness case-mismatch had made every profile
pre-placement decorative), plus machine drift. With both engines warm-started
from the SAME tuned profile, back-to-back at full protocol (`ab/engine_ab.py`):
v0.10.0 60/60 @ 206.0 tok/s, v0.11.0 59/60 @ 206.0 tok/s — **delta +0.0%**.
v0.11.0 is strictly equal-or-better (it keeps its +20% k8v4 edge), so
**v0.11.0 was adopted as the live engine on 2026-12-25** (int8 + spec 4 + the
tuned profile — the config is unchanged). Spec 8 still never pays for itself
(the model drafts ~2.6 tokens regardless of the budget). See
`results/engine_ab.txt` and the correction section of `results/summary.md`.