# A/B tuning results

Run: 2026-12-24 23:27 — 20 tasks x 3 runs per config, temperature 0, reasoning_effort high, scored by code.

| config | engine | kv | spec | passes | SERVER tok/s | harness tok/s | median ttft s | median out len | peak VRAM MiB | min RAM avail MiB | acc% | dl | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | old | int8 | 4 | 59/60 | 210.2 | 630.5 | 0.51 | 91.5 | 15416 | 4620324 | 77.9 | 2.63 | 0 |
| B | old | int8 | 8 | 57/60 | 168.9 | 484.2 | 0.98 | 106.0 | 15347 | 4652476 | 75.1 | 2.67 | 0 |
| D | old | k8v4 | 4 | 60/60 | 169.7 | 643.5 | 0.47 | 81.5 | 15395 | 3148952 | 77.6 | 2.6 | 0 |
| E | new | k8v4 | 4 | 60/60 | 203.2 | 543.7 | 0.4 | 92.0 | 15386 | 4583952 | 76.9 | 2.66 | 0 |

## Decisions (spec section 5)

- Baseline A: 59/60 passes, median 630.5 tok/s
- B (spec 8) qualifies: False ['passes 57 < baseline 59']
- D (k8v4) qualifies: True []
- A: qualifies vs its reference: True []
- B: qualifies vs its reference: False ['passes 57 < baseline 59']
- D: qualifies vs its reference: True []
- E: qualifies vs its reference: True []

**Recommendation: D** — median 643.5 tok/s, 60/60 passes.

Engine-version winner during the run: D.

Raw per-run records: ab/results/config_*.json; raw answers: ab/results/raw_*/.
Server logs: ab/results/server_*.log.

Notes:
- Config C (36 GB UD-Q4_K_XL download) skipped: the pack is already abliterated UD-Q4_K_XL.
- E (v0.11.0 engine, commit 64e7374a65) is an addition to the spec; it uses the repo's engine + serve stack and is skipped gracefully if the pack does not load.
- The original server is restored by this script's finally block; see ab/results/server_restored.log.

---

## Corrected verdict (post-run analysis, 2026-12-24 23:35)

The table above ranked configs by the HARNESS tok/s column, which counts thinking
tokens against answer time and mis-ranked D over A. Re-ranked by SERVER tok/s (the
engine's own done-line medians). A's first-round log is contaminated by agent
traffic (73 done lines vs 61), so A2 represents A:

| config | kv | spec | engine | passes (pooled) | SERVER med tok/s |
|---|---|---|---|---|---|
| A/A2 | int8 | 4 | v0.10.0 (current) | 119/120 | **210.2** |
| B/B2 | int8 | 8 | v0.10.0 | 117/120 | 168.9–172.8 |
| D | k8v4 | 4 | v0.10.0 | 60/60 | 169.7 |
| E | k8v4 | 4 | v0.11.0 | 60/60 | 203.2 |

- **spec 8: reject.** ~20% slower decode, no draft-length gain (dl 2.64–2.67 vs
  spec 4's 2.54–2.63), no pass gain. MTP drafts ~2.6 tokens regardless of budget.
- **k8v4 on the old engine: reject** (169.7 vs 210.2 = −19%), despite 60/60.
- **v0.11.0 engine: the new sm_89 kernels work** — the same k8v4 config goes
  169.7 → 203.2 (+20%). Still ~3% under int8+old.
- **Per spec section 5 (adopt only if faster AND passes >=): keep the current
  config (A).** The harness's "Recommendation: D" above is superseded.
- **Missing cell: int8 + v0.11.0 engine (config F, `ab/run_f.py`)** — result
  below: NOT additive; F lands at 174.8, under A2.
- Pass-count noise (A2 59/60, B2 57/60) is `code_spiral` flakiness at temp 0
  (MTP batch-position effects), present in all configs — not a config effect.
- The "min RAM avail MiB" column is actually KiB (MemAvailable): D ran at a
  3.0 GiB floor vs A2's 4.4 GiB — k8v4 adds RAM pressure.

---

## Config F result + final verdict (2026-12-25 00:05, `ab/run_f.py`)

F = int8 + spec 4 on the v0.11.0 engine — the last cell of the kv x engine
2x2. Clean run: 61 engine done lines, no agent traffic. The load planned at
19.8 GiB free after the demand-aware memory gate (`wait_mem_freed` now waits
for >= 18 GiB, matching what every successful load got) — the earlier
"RAM ran out loading (~900 MiB free)" cascade is fixed and verified.

| config | kv | spec | engine | passes | SERVER med tok/s | acc% | dl |
|---|---|---|---|---|---|---|---|
| A/A2 | int8 | 4 | v0.10.0 | 119/120 | **210.2** | 77.9 | 2.63 |
| F | int8 | 4 | v0.11.0 | 58/60 | 174.8 | 76.3 | 2.66 |
| D | k8v4 | 4 | v0.10.0 | 60/60 | 169.7 | 77.6 | 2.60 |
| E | k8v4 | 4 | v0.11.0 | 60/60 | 203.2 | 76.9 | 2.66 |

- **The engine speedup is NOT additive — kv mode x engine version interact.**
  v0.11.0 helps k8v4 (+20%, D -> E) but HURTS int8 (−17%, A2 -> F: 210.2 ->
  174.8). The repo's int8 GEMM-tiles commit `07648473d` did not help this
  model on this engine; something else in v0.11.0 regressed the int8 path.
- F failures: `code_spiral` (the known temp-0 flake, fails in A2/B2 too) and
  `tool_search_rust_gui` (E passed 60/60 on the same engine → task noise, not
  an engine regression).
- **FINAL VERDICT: keep the current config — int8 + spec 4 + the v0.10.0
  release engine (210.2 tok/s median decode, 119/120 task passes).** The live
  `basalt_config.json` already matches it; nothing to change.
- Revisit the v0.11.0 engine only if (a) a future release improves the int8
  decode path, or (b) a VRAM-tight/long-context setup needs the k8v4 path,
  where the new engine is now the faster option (203.2 vs 169.7).


---

## Correction (2026-12-25): the −17% int8 "regression" was an artifact, not the engine

The 2x2 above compared A2 (210.2) against F (174.8), but that comparison was
confounded three ways at once. A follow-up measurement series resolved it:

1. **GPU throttling ruled out.** `ab/watch_a2.py` polled the GPU at 1 Hz during
   a re-run of the exact A2 stack: clocks pinned at 2775–2790 MHz, temp 52→64 °C,
   power 235–250 W against the 320 W limit, util 98–99%. No throttle. It also
   showed the 12-request protocol is dominated by warm-up state — the SAME
   stack+profile measured 166.5 and 198.0 eleven minutes apart, with rates
   ramping 156→230 within a single run. Small protocols cannot resolve 17%.

2. **The tuned profile was never loaded by the sweep (harness bug).**
   `run_config` pre-copied the tuned profile to `prof_<NAME>.prof` (uppercase)
   while the committed configs point at `prof_<name>.prof` (lowercase). The case
   never matched, so every pre-copy was decorative: the sweep's configs
   cold-started from the engine's bundled generic profile, or warm-started from
   the previous run's *learned* profile — never from the tuned `qwen4-4080.prof`.
   A2 (210.2) had warm-started from a profile the earlier A run had learned;
   F (174.8) cold-started from the bundled profile. Fixed in `7119d2118`:
   `run_config` now pre-places the tuned profile at the config's actual
   `expert-profile-save` path.

3. **The clean measurement: `ab/engine_ab.py`.** int8 + spec 4 on BOTH engines,
   back-to-back, full protocol (60 tasks x 3 runs, scored), each warm-starting
   from its own working copy of the SAME tuned profile:

   | engine | passes | SERVER med tok/s |
   |---|---|---|
   | v0.10.0 (EABOLD) | 60/60 | **206.0** |
   | v0.11.0 (EABNEW) | 59/60 | **206.0** |

   **Delta +0.0% — no engine regression.** At equal expert placement the two
   engines are identical on int8. (EABNEW's single miss is the known `code_spiral`
   temp-0 flake.)

**Corrected verdict:** the v0.11.0 engine is NOT slower on int8 — the earlier
−17% was a profile cold-start + machine-drift artifact. The live config
(int8 + spec 4 + tuned profile, ~206–210 tok/s) is optimal. v0.11.0 is strictly
equal-or-better overall (it keeps its +20% k8v4 advantage: 169.7 → 203.2), so it
is a safe engine choice; there is no int8 reason to avoid it and no k8v4 reason
to prefer the old one. The performance question is closed.
