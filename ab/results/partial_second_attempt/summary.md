# A/B tuning results

Run: 2026-12-24 22:36 — 20 tasks x 3 runs per config, temperature 0, reasoning_effort high, scored by code.

| config | engine | kv | spec | passes | SERVER tok/s | harness tok/s | median ttft s | median out len | peak VRAM MiB | min RAM avail MiB | acc% | dl | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | old | ? | ? | STARTUP FAILED: harness error: 'prompt' | | | | | | | | | |
| B | old | ? | ? | STARTUP FAILED: harness error: 'prompt' | | | | | | | | | |
| D | old | ? | ? | STARTUP FAILED: harness error: 'prompt' | | | | | | | | | |
| E | ? | ? | ? | STARTUP FAILED: winner config failed to start | | | | | | | | | |

## Decisions (spec section 5)

- Baseline A: 41/45 passes, median 437.3 tok/s
- B (spec 8) qualifies: False ['passes 40 < baseline 41', 'crash/OOM (crashed=True, error_runs=0)']
- D (k8v4) qualifies: False ['passes 40 < baseline 41', 'crash/OOM (crashed=True, error_runs=0)']

**Recommendation: keep the original (A)** — nothing qualified.

Engine-version winner during the run: A.

Raw per-run records: ab/results/config_*.json; raw answers: ab/results/raw_*/.
Server logs: ab/results/server_*.log.

Notes:
- Config C (36 GB UD-Q4_K_XL download) skipped: the pack is already abliterated UD-Q4_K_XL.
- E (v0.11.0 engine, commit 64e7374a65) is an addition to the spec; it uses the repo's engine + serve stack and is skipped gracefully if the pack does not load.
- The original server is restored by this script's finally block; see ab/results/server_restored.log.
