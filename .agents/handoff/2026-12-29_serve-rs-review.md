# Handoff: serve-rs review and fixes (2026-12-29)

Author: Code Puppy session `code-puppy-439808`, for Christian Close (cclose2).
Read `.agents/skills/serve-rs-dev/SKILL.md` first: it holds the exact commands, scripts, baseline
and pitfalls. This file holds *state* and *what to do next*.

## 1. Task as the user gave it

> review https://github.com/ChristianClose/Basalt-Ada.git, specifically the serve-rs folder, and
> look for any issues or performance problems. After review, give me a brief breakdown of what you
> found.

Then, in order: "have subagents help with implementation" (so fixes were made, not just reported),
"yes, go" (to attempt the generation-cancel-on-disconnect work), and "write a skill and handoff
... commit and push to its own branch on origin" (this file).

## 2. Where everything is

- Local clone: `C:\Users\cclose2\Documents\puppy_workspace\review-basalt-ada` (WSL path
  `/mnt/c/Users/cclose2/Documents/puppy_workspace/review-basalt-ada`).
- Remote: `origin` = `https://github.com/ChristianClose/Basalt-Ada.git`. `origin/main` is
  `69bc902` and is the base of all the work below.
- Work branch (local only, never pushed on its own): `fix/serve-rs-review-findings`.
- This handoff and the skill are on branch **`handoff/serve-rs-review-2026-12-29`**, which is the
  work branch plus one documentation commit, so every commit hash below resolves there.
- Helper scripts (WSL wrapper, test runner with the six-test baseline, toolchain setup, a mutation
  example) are committed in `.agents/skills/serve-rs-dev/scripts/`; the skill's section 1.1 lists
  them. They hard-code this machine's repo path and the WSL distro name `archlinux`.
- `basalt-ada-fixes.patch` at the repo root is **not mine**: it was committed on `main` in
  `69bc902`. Leave it alone.

## 3. What was found and fixed (all in `serve-rs/src`, 5 commits on top of `69bc902`)

| Commit | Problem found | Fix |
|---|---|---|
| `684053f` `engine.rs` | `terminate()` called `Handle::block_on`, which **panics** when called from an async context, and a stdout feeder calls it on a `Fatal` line. Separately `batch_run()` kept returning a *dead* shared run forever after an engine restart. | `terminate` uses `try_lock` + `start_kill`, with a spawned fallback when the lock is held. An ended shared run is treated as stale and rebuilt. |
| `60d4034` `handler_raw.rs`, `openai.rs`, `anthropic.rs`, `responses.rs`, `handler_control.rs`, `config.rs`, `flag_table.rs`, `service_run.rs` | (a) Async handlers ran synchronous, possibly very long work (queue wait, model load, prompt prepare, a whole non-streaming generation) directly on tokio workers: a few queued requests stalled health checks, auth and the console. (b) Runtime reads relative to `CARGO_MANIFEST_DIR` (works from a source checkout, fails in a packaged install). (c) In the retry branch of `service_run.rs` an error skipped the cleanup path so `settle_request` never ran. | (a) New `blocking()` helper (`block_in_place` on multi-thread runtimes) wraps those calls. (b) `data/flags.toml` is embedded with `include_str!`; the install root is found from the executable with a working-directory fallback; the `cmake/models.cmake` read became test-only. (c) Retry-branch errors go through the common cleanup so `settle_request` runs. |
| `310e6f3` `handler_control.rs` | The control routes `unload`, `sleep`, `pause`, `await_model` still blocked workers. | Wrapped with `blocking()`. |
| `bea727c` `handler_raw.rs` (+3 call sites) | A request queued for a turn, whose client disconnected, still got a turn, loaded the model and generated a reply: the wait was inline so a dropped handler future could not run. | `wait_for_turn_async`: wait on the blocking pool, dropping the future sets an `AtomicBool` that the wait checks every poll beat (0.5 s), so it ends with `ClientGone` and the `TurnGuard` leaves the queue. Wired into chat, `/v1/messages`, `/v1/responses` and `/completions`. 3 tests in `queue_wait_tests`. |
| `d4ca784` `handler_raw.rs` (+3 call sites) | A **non-streaming** generation ran inline, so a disconnect could not stop it; the run's `cancel` event was never wired to anything. | `run_unless_dropped(&cancel, work)`: run on the blocking pool, dropping the future sets `cancel`. The `TurnGuard` moves into the job so the turn is held until the run really ends (otherwise the next request could start on the engine while the cancelled run winds down). Wired into the same four handlers. 2 tests in `run_tests`. |

Streaming handlers needed no cancel wiring: their spawned thread stops when `tx.send` fails, and
the engine emits `ServiceItem::Ping` heartbeats while it runs (`service_run.rs:754`, `:1455`).
The one exception is documented in 5.3.

## 4. Verified state at `d4ca784` (what is proven and what is not)

Proven, by running it:
- `.agents\skills\serve-rs-dev\scripts\wslrun.cmd test.sh`: `2030 passed; 6 failed; 3 ignored`; "NEW failures vs baseline"
  is empty; the six are exactly the baseline list in the skill (environment: root user, no CUDA
  driver, CRLF `models.cmake`).
- The log shows `Compiling basalt-server` then `Finished test profile` (a real rebuild), and no
  `warning:` from our code.
- Mutation checks: with `SetOnDrop::drop` neutered, `set_on_drop_sets_its_flag_only_when_dropped`
  and `dropping_the_async_wait_releases_its_blocking_thread` fail; with `CancelOnDrop::drop`
  neutered, `dropping_the_future_cancels_the_run` fails. Files were restored (`git status` clean).
- `dropping_the_async_wait_releases_its_blocking_thread` used to **hang** on failure (a panic
  unwinding through `Runtime::drop`); it now fails cleanly (`catch_unwind` + `shutdown_timeout`).

NOT proven (be honest about these in any report):
- The server was **never started** and no real request was sent. No GPU, no model, no CUDA.
- The wiring at the 4 non-streaming and 4 queue-wait call sites is verified only by compiling and
  by reading the diff. There is **no handler-level test** that sends a request and drops it.
- That the engine actually honours `cancel` promptly mid-generation with a real model:
  `cancel.is_set()` is checked in `engine_batch.rs:923` and `service_run.rs:~980`, but the
  latency was not measured.
- The release-build `root()` path (install root found from the executable): tests take the
  working-directory fallback, so only a real packaged build exercises the new branch.
- Nothing was pushed except this handoff branch. Nothing was opened as a PR.

## 5. Open work, in the order I would do it

Each item says where to look and what "done" means. Do one per commit; mutation-check any test.

### 5.1 Handler-level disconnect tests (highest value, smallest risk)
Why: the four call sites of `run_unless_dropped` and the four of `wait_for_turn_async` are only
compile-checked. Goal: for at least one handler (start with `/completions` in `handler_raw.rs`, it
has the simplest seams), call the handler future with a unit whose `run_raw` blocks until
`args.cancel.is_set()`, drop the future (`tokio::time::timeout(100ms, handler_future)`), then
assert the unit observed `cancel` and that the turn was released afterwards
(`router.wait(&next_turn, Some(0.0)) == Ok(true)`). Look at how `responses.rs`/`anthropic.rs` tests
build a `RouterUnit` and an `AppState`. Done = a test that fails when the
`run_unless_dropped(...)` call is replaced by the old inline `blocking(...)` (mutation-check it).

### 5.2 Thread-per-waiting-request (design change, do not start without a quick measurement)
`wait_for_turn_async` and `run_unless_dropped` both use `tokio::task::spawn_blocking`. tokio's
default `max_blocking_threads` is 512, shared by *all* blocking work. With a long queue (see
`RouterConfig.max_queue` default in `router.rs`) waiters and running generations compete for that
pool; if it is exhausted a run cannot start although the turn was granted. Options, cheapest
first: (1) read `max_queue`'s default and the runtime builder in `main.rs`/`server.rs`; if the
queue cap is far below the pool size, document the invariant in a comment and stop; (2) replace the
condvar wait with an async notification (`tokio::sync::Notify`/`watch`) owned by `Router`, so a
waiter is a task, not a thread. (2) touches `router.rs` (`Router::wait`, `join`, the grant path,
`poll_s`, `check_timeout`); keep the synchronous `wait` for the sync callers (kobold, control
routes) or convert them all. Also check one possible latency issue: does the grant path notify the
condvar, or is a queued turn only noticed at the next 0.5 s beat (`TURN_POLL_S`,
`handler_routes.rs:108`)? Unverified; a test that measures the time from `leave(first)` to the
queued wait returning would settle it.

### 5.3 Disconnect during the service-level queue wait (streaming)
`service_run.rs:1183` and `service_raw.rs:390` pass `let mut keepalive = || true;` to
`self.wait_turn(...)`: no ping is emitted while the *service's own* queue is waited on, and the
consumer's departure is "noticed at the first emit" (comment at `service_run.rs:1178-1182`). For
streaming requests that queue at the service level, a vanished client therefore holds its place
until the first token. Fix idea: give `ChatRunArgs`/the raw args a consumer-alive probe or set
`args.cancel` when the SSE body is dropped (a stream wrapper that owns a `CancelOnDrop`; the type
is currently private to `handler_raw.rs`, make it `pub(crate)` and disarm it when the stream ends).
Done = a test where the stream is dropped while the unit is queued and the request leaves.

### 5.4 Kobold generate path and control `load` routes
`kobold_generate_core` (`handler_raw.rs`) and the control `load` routes are synchronous functions
wrapped in `blocking()`. They no longer starve the runtime, but they are not disconnect-cancellable
(no future to drop). Converting them is a larger rework; only do it if a user-visible problem
exists. Do not duplicate `run_unless_dropped` logic: reuse it.

### 5.5 Release-build `root()`
Build `serve-rs` in release, copy the binary to a directory with no `Cargo.toml` above it, start it
and confirm the flags table loads (no `CARGO_MANIFEST_DIR` reads remain). Needs a machine that can
build the package; the WSL box here has no CUDA, but `serve-rs` alone builds there.

### 5.6 Housekeeping that is yours to decide
- `handler_raw.rs` is about 2100 lines; the helpers (`blocking`, `wait_for_turn_async`,
  `run_unless_dropped`, `CancelOnDrop`, `SetOnDrop`, their three test modules) are cohesive enough
  to move to a `handler_blocking.rs` module in one mechanical commit. Only if you will touch them again.
- The session's scratch scripts (`_tools/mutate1.sh`, `mutate2.sh`, `probe*.sh`, `peek.sh`,
  `add_python.sh`, `fix_python.sh`) stay in the original author's git-excluded `_tools/` and are
  not needed: `scripts/mutate_example.sh` supersedes the mutation ones.

## 6. Do not

- Do not amend or force-push; do not push `fix/serve-rs-review-findings` or open a PR without the
  user's go-ahead (AGENTS.md: "Don't push or publish anywhere without the user's approval").
- Do not add run scripts anywhere but `.agents/skills/serve-rs-dev/scripts/`, and not to `tools/` or CI (CONTRIBUTING: no run scripts are shipped).
- Do not add a flag or an environment variable to make a fix optional; the repo has one fast path.
- Do not "fix" the six baseline failures by editing tests: they are environment-specific.
- Do not claim the disconnect behaviour works end to end: only the helpers are tested.
- Do not touch `basalt-ada-fixes.patch`.

## 7. Verify this handoff is still true (2 minutes)

```
git fetch origin
git log --oneline origin/handoff/serve-rs-review-2026-12-29 -8
git diff --stat 69bc902..d4ca784 -- serve-rs     # 9 source files across the 5 commits
.agents\skills\serve-rs-dev\scripts\wslrun.cmd test.sh   # expect 2030 passed / 6 failed / no NEW failures
```
If the test numbers differ, trust the run, not this file, and update section 4.
