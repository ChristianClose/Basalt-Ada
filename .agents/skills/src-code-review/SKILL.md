---
name: src-code-review
description: Structured code-review workflow for Basalt-Ada C++/CUDA sources in `src/`. Use when reviewing `src/` for magic numbers and unnamed constants, splitting oversized (>600-line) files, logging defects/performance issues without breaking behavior, checking compiler warnings and test coverage, and verifying changes with CTest on Ada (`sm_89`).
---

# Basalt-Ada `src/` Code Review Skill

Follow `AGENTS.md` and `CONTRIBUTING.md` before changing any code. Keep edits minimal, behavior-preserving, and verified by build + tests.

## 1. Establish Baseline

1. Check GPU memory and running servers before running GPU tests (`nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader`). A running `basalt --serve` process causes unrelated `cudaMalloc: out of memory` test failures.
2. Check host RAM (`free -h`) and tune build parallelism (`cmake --build build-opt -j4` when tight).
3. Record baseline warnings and test counts:
   - Configure with `-DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON`.
   - Build and grep compiler output for `warning` / `error`.
   - Run `ctest --output-on-failure` (or `-L cpu` when GPU is unavailable).

## 2. Magic Numbers & Semantic Constants

Use repeated-literal scanning across non-test, non-vendored files (skip `src/kernels/cpu/ggml/`, `src/prefill/mmq/`, `src/vision/stb_image.h`, and test/parity files where literals are expected values).

- **Binary byte units**: use `include/basalt/units.hpp` (`kBytesPerKiB`, `kBytesPerMiB`, `kBytesPerGiB`, `kBytesPerKiBF`, `kBytesPerMiBF`, `kBytesPerGiBF`, `to_kib`, `to_mib`, `to_gib`, `kib_to_bytes`, `mib_to_bytes`, `gib_to_bytes`). Never write raw `1073741824.0`, `1048576.0`, or `1024.0 * 1024.0`.
- **Be careful with identical numeric values carrying different meanings**: e.g., `1048576` is a context token count in `context_policy` and `zha.cu`, not MiB. Always inspect context before replacing.
- **File-local constants**: place semantic `constexpr` constants in an anonymous namespace at the top of the `.cpp`/`.cu` (or in the internal header if shared across split TUs).
- **Preserve exact numeric types and arithmetic order** in GPU kernels and parity-checked paths so bitwise output stays identical.
- **Avoid churn in vendored code**: leave third-party files (`ggml/`, `mmq/`, `stb_image.h`) untouched.

## 3. Splitting Files Over 600 Lines

Basalt-Ada's `tools/check_file_lines.py` enforces a 1000-line ceiling (skipping vendored files). For review hygiene targeting 600 lines:

1. Find candidates: `find src -type f \( -name '*.cpp' -o -name '*.cu' -o -name '*.hpp' -o -name '*.cuh' \) | xargs wc -l | awk '$1>600 && $2!="total"' | sort -rn`.
2. Split only along cohesive responsibilities (e.g., `foo_parse.cpp`, `foo_plan.cpp`, `foo_io.cpp`) with a shared private header (`foo_internal.hpp`) if helpers must be shared.
3. Update the owning CMake file (`cmake/core_libs.cmake`, `src/models/<model>/<model>.cmake`, etc.).
4. Keep `.cu` translation units fast and independent; never include one `.cu` from another (`tools/check_cu_includes.sh`).
5. Never split vendored files or auto-generated/table files.

## 4. Defect & Performance Audit Checklist

While reviewing a file, log concrete, line-cited findings (do not speculatively "fix" unrelated behavior during a refactor commit):

- **Integer safety**: `int` vs `int64_t` vs `size_t` truncation or signed/unsigned mismatch on byte offsets, tensor sizes, token counts, and loop bounds.
- **Bounds & null safety**: unchecked pointers, empty vectors (`front()`/`back()`), division by zero, unbounded parser recursion or allocation on untrusted input.
- **Concurrency & ownership**: data races, lock ordering, missing cleanup on error paths, dangling references across async/thread boundaries, use-after-move.
- **Duplicated constants/logic**: same formula or limit defined in two files that can drift.
- **Hot-path performance**: needless copies, allocations inside decode/token loops, O(n^2) scans, repeated syscalls in loops, stack frames with confirmed `ptxas` spill stores/loads (verify with `ptxas -v`, not `cuobjdump STACK:` alone).
- **Dead code**: unused functions/variables (note for deletion in a dedicated commit per `CONTRIBUTING.md`).

Verify every finding against surrounding code before recording it, and classify severity as HIGH (wrong result/crash), MED (edge-case bug or real perf cost), or LOW (maintainability/tidy).

## 5. Tests & Repository Checks

- Place unit tests in `tests/<area>/<name>_test.cpp` (mirroring `src/<area>/`) and register them in CMake via `basalt_cpu_test` or `basalt_gpu_test`.
- Keep tests deterministic, fast, and checking both normal and edge cases (zero, boundary, negative/error paths).
- Run repo hygiene checks when applicable:
  - `tools/check_stderr_logging.sh` (all engine stderr output goes through `include/basalt/log.hpp`).
  - `tools/check_cu_includes.sh` (no `.cu` includes another `.cu`).
  - `python3 tools/check_file_lines.py` (line limits & file classification).
- Confirm zero new compiler warnings (and fix existing ones in touched files).

## 6. Committing & Reporting

- Separate concerns into logical commits (e.g., warning fixes, shared unit constants, file splits, new unit tests).
- Never amend or force-push; always make new commits.
- Report exact evidence: commands run, warning count before/after, tests passed/failed (and any environment-blocked skips with reason).
