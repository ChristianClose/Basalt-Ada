---
name: serve-rs-dev
description: How to build, test, change and verify the Rust server in `serve-rs/` of Basalt-Ada from a Windows machine with WSL. Use for any task that edits serve-rs, runs its tests, or needs the exact toolchain/WSL setup, the six known-bad baseline tests, the mutation-check habit, tokio blocking/cancellation patterns used in the handlers, or the repo's contribution rules. Written from the 2026-12-29 review session; read `.agents/handoff/2026-12-29_serve-rs-review.md` first for current state.
---

# serve-rs development (Windows host + WSL archlinux)

`serve-rs/` is the Rust (axum/tokio) HTTP server in front of the Basalt engine. It is the only
thing this skill covers. The C++/CUDA engine, `serve/` (Python) and the GPU paths are out of scope
and cannot be built or run on the machine this was written on (no CUDA driver).

## 0. Repo rules that bind every change (AGENTS.md + CONTRIBUTING.md; read both once)

- **No amends, no force-pushes.** Always new commits.
- **Do not push or publish anywhere without the user's approval.** The user said so explicitly for
  the handoff branch only; every other push needs a fresh yes. Ask for a GitHub login only if the
  push prompts (Git Credential Manager, `credential.helper=manager`).
- **No shims, no dead code.** A removed/renamed thing is simply gone; dead code is deleted in its
  own commit. So: do not leave `#[allow(dead_code)]` helpers "for later".
- **No environment-variable knobs.** Settings are CLI flags or config entries.
- **Don't write tools nobody asked for.** The `_tools/` scripts below are local, git-excluded
  (`.git/info/exclude` lists `_tools/`) and must never be committed. "No run scripts are shipped".
- **Logic exists once; read similar code first.** Reuse the existing helper before adding another.
- **Flag odd numbers; read before answering.** Say "unverified" when it is.
- Keep files under about 600 lines where practical. `handler_raw.rs` is already ~2100 lines; do
  not make it worse without a reason, and prefer a new module for anything new and cohesive.

## 1. The environment

Everything compiles and tests inside the WSL distro **`archlinux`** as root. The Windows host
only edits files (they are shared via `/mnt/c/...`) and calls `wsl`.

- Repo (Windows): `C:\Users\cclose2\Documents\puppy_workspace\review-basalt-ada`
- Same path in WSL: `/mnt/c/Users/cclose2/Documents/puppy_workspace/review-basalt-ada`
- Rust crate dir: `serve-rs/` (binary target `basalt-server`).
- Cargo target dir is **`$HOME/basalt-target` inside WSL** (ext4, fast). Never point it at `/mnt/c`.
- Toolchain: conda-forge gcc/cmake/perl in `~/toolchain`, Rust via rustup in `~/.cargo`.
- The machine is behind the Walmart proxy; WSL has `NO_PROXY='*'` and proxies unset. Crates come
  from Artifactory (`~/.cargo/config.toml`, `sparse+https://generic.ci.artifacts.walmart.com/artifactory/api/cargo/rust-lang-cargo-release-remote/index/`).
  Requires VPN or Eagle WiFi.
- The files in `_tools/` are CRLF on Windows. `wslrun.cmd` strips `\r` before piping to bash.
  If you create a `.sh` with the editor, it is fine; if you ever run one directly in WSL, use
  `tr -d '\r' < file | bash`.

### 1.1 Recreate the local helper scripts (they are NOT in git)

Create `_tools/` in the repo root (git-excluded already) with these exact files.

`_tools/wslrun.cmd` (usage: `_tools\wslrun.cmd test.sh` from the repo root):
```
@echo off
rem usage: wslrun.cmd <script.sh>   (runs a bash script inside the archlinux WSL distro, stripping CRLF)
wsl -d archlinux -- bash -c "tr -d '\r' < /mnt/c/Users/cclose2/Documents/puppy_workspace/review-basalt-ada/_tools/%1 | bash"
```

`_tools/env.sh` (sourced by every other script; sets PATH, target dir, cwd = `serve-rs/`):
```
export NO_PROXY='*' no_proxy='*'
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export PATH=$HOME/toolchain/bin:$HOME/.cargo/bin:$PATH
export CARGO_TARGET_DIR=$HOME/basalt-target
export CC=$HOME/toolchain/bin/cc
export CXX=$HOME/toolchain/bin/c++
cd /mnt/c/Users/cclose2/Documents/puppy_workspace/review-basalt-ada/serve-rs
```

`_tools/test.sh` (full suite; prints only NEW failures versus the baseline):
```
source <(tr -d '\r' < /mnt/c/Users/cclose2/Documents/puppy_workspace/review-basalt-ada/_tools/env.sh)
cargo test --no-fail-fast -- $TEST_FILTER > ~/test.log 2>&1
grep -E '^(error(\[|:)|warning: unused)' ~/test.log | head -30
grep -B2 -A12 -E '^error(\[E[0-9]+\])?:' ~/test.log | head -80
grep -E '^test result' ~/test.log
sed -n '/^failures:$/,$p' ~/test.log | grep -E '^    [a-z_:0-9]+$' | sort -u > ~/failures.txt
echo "--- NEW failures vs baseline:"; comm -13 ~/baseline_failures.txt ~/failures.txt
echo "--- end"
```
(`$TEST_FILTER` is empty when run through `wslrun.cmd`, so it runs everything.)

The baseline file lives in WSL, not in the repo. Recreate it if `~/baseline_failures.txt` is
missing (sorted, 4-space indent, exactly this):
```
    config_edit::file_tests::a_read_only_file_or_folder_gives_lines_to_paste
    config_text::text_tests::no_file_and_read_only
    engine::tests::the_production_engine_sleeps_and_wakes_over_its_command_channel
    engine::tests::the_production_engine_unloads_over_its_command_channel
    flag_table::tests::the_real_table_has_no_problems
    start_checks::start_checks_tests::model_file_problems_names_what_is_missing
```
Create it with: `wsl -d archlinux -- bash -c "cat > ~/baseline_failures.txt"` (paste, Ctrl-D) or a
small `.sh` using a here-doc.

**Why those six fail here (environment, not bugs).** Established during the session; the first
five are directly evidenced, the sixth is by elimination, so re-check if one ever changes:
- three assume a non-root user (read-only file checks pass trivially for root): the two
  `config_*` read-only tests and `start_checks::model_file_problems_names_what_is_missing`;
- two need a real CUDA driver (`CUresult 801`): the two `engine::tests::the_production_engine_*`;
- one reads `cmake/models.cmake`, which has CRLF line endings on this checkout:
  `flag_table::tests::the_real_table_has_no_problems`.
A seventh failure, or any name not in that list, is yours until proven otherwise.

`_tools/setup_toolchain.sh` (only if `~/toolchain` or `~/.cargo` is missing; it is idempotent):
```
set -e
A=https://generic.ci.artifacts.walmart.com/artifactory
export NO_PROXY='*' no_proxy='*'
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
mkdir -p ~/.local/bin ~/tmp-dl
cd ~/tmp-dl
if [ ! -x ~/.local/bin/micromamba ]; then
  curl -fsSL -o mm.tar.bz2 "$A/conda-forge-releases-conda-release-remote/linux-64/micromamba-2.3.3-0.tar.bz2"
  tar -xjf mm.tar.bz2 bin/micromamba
  mv bin/micromamba ~/.local/bin/micromamba
fi
export MAMBA_ROOT_PREFIX=~/mamba
if [ ! -d ~/toolchain ]; then
  ~/.local/bin/micromamba create -y -p ~/toolchain --override-channels \
    -c "$A/api/conda/conda-forge-releases-conda-release-remote" \
    gcc_linux-64 gxx_linux-64 cmake make binutils pkg-config perl
fi
ln -sf ~/toolchain/bin/x86_64-conda-linux-gnu-gcc ~/toolchain/bin/cc
ln -sf ~/toolchain/bin/x86_64-conda-linux-gnu-gcc ~/toolchain/bin/gcc
ln -sf ~/toolchain/bin/x86_64-conda-linux-gnu-g++ ~/toolchain/bin/c++
export RUSTUP_DIST_SERVER="$A/static-rust-lang-generic-release-remote"
export RUSTUP_UPDATE_ROOT="$A/static-rust-lang-generic-release-remote/rustup"
if [ ! -x ~/.cargo/bin/rustup ]; then
  curl -fsSL -o rustup-init "$A/static-rust-lang-generic-release-remote/rustup/dist/x86_64-unknown-linux-gnu/rustup-init"
  chmod +x rustup-init
  ./rustup-init -y --profile minimal --default-toolchain stable --no-modify-path
fi
mkdir -p ~/.cargo
cat > ~/.cargo/config.toml <<EOF
[source.crates-io]
replace-with = "walmart"
[source.walmart]
registry = "sparse+$A/api/cargo/rust-lang-cargo-release-remote/index/"
[net]
git-fetch-with-cli = false
EOF
```

## 2. The inner loop

1. Edit on the Windows side.
2. Full check: `_tools\wslrun.cmd test.sh` from the repo root (about 45-50 s; the first build after a
   cache loss is several minutes). Expected at commit `d4ca784`:
   `test result: FAILED. 2030 passed; 6 failed; 3 ignored` and **empty** "NEW failures vs baseline".
3. A filtered run: write a throwaway script that sources `env.sh` and runs
   `cargo test -- <filter> 2>&1 | grep -E '^test |test result'`. `wslrun.cmd` cannot pass env vars
   or arguments, which is why filters live inside a script.
4. Check the log really rebuilt: `wsl -d archlinux -- bash -c "grep -E 'Compiling|Finished' ~/test.log"`.
   Two identical timings in a row once made me suspicious; the log showed it had recompiled.
5. Format/lint only what you touched. `cargo fmt` over the whole crate would produce unrelated
   churn; check `git diff --stat` stays small before committing.
6. Commit small, with a body that says why. No amends.

## 3. Mutation check: do this for every new test (non-negotiable)

A test that passed the first time it compiled proves nothing yet. Break the production line the
test exists for, run the test, expect FAILED, restore. Template (`_tools/mutate_template.sh`):
```
source <(tr -d '\r' < /mnt/c/Users/cclose2/Documents/puppy_workspace/review-basalt-ada/_tools/env.sh)
F=/mnt/c/Users/cclose2/Documents/puppy_workspace/review-basalt-ada/serve-rs/src/<FILE>.rs
cp $F /tmp/backup.rs
python3 - <<'EOF'
p='/mnt/c/Users/cclose2/Documents/puppy_workspace/review-basalt-ada/serve-rs/src/<FILE>.rs'
s=open(p,newline='').read()
old='<EXACT ONE-LINE PRODUCTION STATEMENT>'
assert s.count(old)==1
open(p,'w',newline='').write(s.replace(old,'<NEUTERED STATEMENT>'))
print("mutated")
EOF
timeout 200 cargo test -- <test_module_filter> 2>&1 | grep -E '^test |test result' | cut -c1-200
cp /tmp/backup.rs $F
echo restored
```
Rules: `assert s.count(old)==1` guards against hitting the wrong line; `newline=''` keeps CRLF/LF
untouched; the restore line runs unconditionally; afterwards run `git diff --stat` and confirm the
mutated file shows only your intended edits. The two mutations done in the session: neutering
`SetOnDrop::drop` and `CancelOnDrop::drop` made the corresponding tests fail.

## 4. Patterns used in the handlers (reuse them, do not reinvent)

All live in `serve-rs/src/handler_raw.rs`.

| Helper | Use it when | Notes |
|---|---|---|
| `blocking(work)` (~l.660) | short/medium synchronous work in an `async` handler: model load, `prepare`, control routes | `block_in_place` on a multi-thread runtime, runs in place on a current-thread runtime (unit tests). **Not** cancellable and still occupies a thread. |
| `wait_for_turn_async(&router,&turn).await` (~l.639) | the queue wait for a turn | `spawn_blocking` around `wait_for_turn_until`; dropping the future sets an `AtomicBool` the wait checks each beat (`TURN_POLL_S = 0.5`, `handler_routes.rs:108`), so a disconnected client leaves the queue within one beat. |
| `run_unless_dropped(&cancel, move \|\| ...).await` (~l.689) | a **non-streaming** generation | `work` must own everything (`'static`): move in `unit`, `args`, the `TurnGuard` (`let _guard = guard;`), emitter and collectors; return them in a tuple. Clone `args.cancel` **before** `args` moves. Dropping the future sets `cancel`; the turn is held until the run really ends. `Err(ServerFailure)` only on runtime shutdown, map it with the handler's existing failure responder (`server_failure_response`, `anthropic_server_failure`, `responses_server_failure`). |

Streaming handlers spawn a `std::thread` that owns the `TurnGuard` and sends events over an
unbounded channel; they stop when `tx.send` fails (`ServiceFlow::Stop`). The engine emits
`ServiceItem::Ping` heartbeats during prefill/generation (`service_run.rs:754`, `:1455`), so a
vanished client is noticed within a heartbeat once the run is active.

### tokio test pitfalls hit in this session

- `#[tokio::test]` cannot cap the blocking pool; build the runtime manually
  (`Builder::new_multi_thread().worker_threads(2).max_blocking_threads(1)`) when the test is
  about blocking-thread release.
- **A panic (failed assert) inside `runtime.block_on` unwinds through `Runtime::drop`, which waits
  forever for a stuck `spawn_blocking` thread: the test hangs instead of failing.** Wrap in
  `std::panic::catch_unwind(AssertUnwindSafe(..))`, call `runtime.shutdown_timeout(..)`, then
  `resume_unwind`. See `dropping_the_async_wait_releases_its_blocking_thread` in
  `queue_wait_tests`.
- Report a background thread's outcome over an `mpsc` channel and use `recv_timeout`; never
  `join()` a thread that a regression could leave running.
- The router's own test fixtures are private to `router.rs`'s test module. Other modules build a
  minimal `RouterUnit` of their own: `TestUnit` in `handler_raw.rs`'s `queue_wait_tests` (about 30
  lines, every seam at its default). Its helper `queued_behind_a_granted_turn()` shows how to get
  one granted and one queued turn deterministically: a lone unmanaged model starts loaded;
  `RouterConfig { max_queue: 8, ..RouterConfig::default() }` bounds the queue, which is what makes
  a second `router.join(&unit, &JoinOpts { generation: true, ..JoinOpts::default() })` wait; assert
  the states with `router.wait(&turn, Some(0.0))` (`Ok(true)` granted, `Ok(false)` queued). Clean
  up with `router.leave(&turn)` for both turns and `router.stop()`.

## 5. Working with the editor/tools (lessons that cost time)

- `replace_in_file` with several replacements applies them in order and **aborts the whole call
  if one `old_str` is unchanged/not found**. Do not include a no-op entry. Re-read the file
  afterwards, in a *separate* step: a `read_file` issued in the same parallel batch as an edit can
  return the pre-edit content and make you "fix" a correct file.
- `grep` takes ripgrep syntax, regex by default: escape `(`, `|`; flags like `-m3` are
  unsupported. Large outputs spill to a handle; read it with a `pattern`.
- Subagents cannot compile. When delegating, give them one file or one function, the exact helper
  signature, "do not run cargo/git", and ask them to list any assumption (Send bounds, visibility).
  Then compile, **read the diff**, and mutation-check yourself. All three rounds of delegated edits
  this session compiled first time after an explicit review of the diff.
- Never run two `cargo` invocations at once against `~/basalt-target` (it locks, and a build over a
  half-edited tree gives misleading errors). Do not let subagents edit while you build.

## 6. Done checklist for any serve-rs change

1. `_tools\wslrun.cmd test.sh` shows an empty "NEW failures vs baseline" and no new warnings
   (`grep -c '^warning' ~/test.log` in WSL, compare with before).
2. Every new test has been mutation-checked (section 3) and the file was restored.
3. `git diff --stat` shows only intended files; `git status --short` shows no stray files.
4. Commit message: first line `serve-rs: <what>`, body explains the cause and the fix.
5. Nothing pushed unless the user said so for that branch.
6. The handoff file's "state" and "open work" sections are updated if the picture changed.
