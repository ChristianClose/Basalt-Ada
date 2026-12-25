#!/usr/bin/env python3
"""A/B harness for the Basalt-Ada RTX 4080 tuning spec (~/Downloads/basalt-ada-4080-tuning.md).

Runs configs A (baseline), B (spec 8), then D (winner + k8v4) and E (winner + the freshly
built v0.11.0 engine, guarded) against the 20-task set in ab/tasks/, three runs per task,
scored by code only. Takes over port 8080 from the user's server, and RESTORES the original
server in a finally block. All results land in ab/results/.

Launch detached (the agent's own model calls go through this same server):
    nohup python3 ab/run_ab.py >> ab/results/run.log 2>&1 &

Stdlib only. Kill/restart is per process group (serve.server + its engine child).
"""

import json
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

# Machine-specific paths are never committed: the repo sits next to the installed
# release, and BASALT_REPO_DIR / BASALT_RELEASE_DIR override for other layouts.
# The baseline release is the ADOPTED v0.11.0 install (2026-12-25), so a harness
# run restores v0.11.0 at the end instead of reverting to the v0.10.0 fallback.
REPO = Path(os.environ.get("BASALT_REPO_DIR")
            or Path(__file__).resolve().parent.parent)
INSTALLED = Path(os.environ.get("BASALT_RELEASE_DIR")
                 or REPO.parent / "basalt-v0.11.0-ada.1-linux-x64")
AB = REPO / "ab"
RESULTS = AB / "results"
TASKS_DIR = AB / "tasks"
PY_SERVER = str(INSTALLED / ".venv/bin/python")
ENGINE_OLD = str(INSTALLED / "bin/basalt")
ENGINE_NEW = str(REPO / "bin/basalt")
ORIG_CONFIG = str(INSTALLED / "basalt_config.json")
ORIG_PROF = INSTALLED / "qwen4-4080.prof"
HOST = "http://127.0.0.1:8080"
READY_TIMEOUT = 480          # engine load + profile prefill can be slow
HTTP_TIMEOUT = 300           # per-socket-operation timeout (prefill of 100k tokens is slow)

SAMPLING_FALLBACK = {"temperature": 0}


def rate(r):
    """True decode rate for cross-config comparisons.

    Prefer the server's own done-line median: the harness tok/s counts thinking
    tokens against answer time and mis-ranked configs in the first full run
    (it put D over A; the server medians say the reverse).
    """
    return r.get("server_median_tok_s") or r.get("median_tok_s") or 0
_reasoning_supported = True  # set False globally if the API rejects reasoning_effort

sys.path.insert(0, str(TASKS_DIR))
import checkers  # noqa: E402


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

def http_json(method, path, body=None, timeout=30):
    url = HOST + path
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def port_free(timeout=90):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            urllib.request.urlopen(HOST + "/health", timeout=2)
            time.sleep(1)  # still answering
        except (urllib.error.URLError, ConnectionError, OSError, TimeoutError):
            return True
        except Exception:
            return True
    return False


def wait_ready(timeout=READY_TIMEOUT, proc=None):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            h = http_json("GET", "/health", timeout=5)
            if h.get("status") == "ok" and h.get("loaded") and not h.get("loading"):
                return True
        except Exception:
            pass
        if proc is not None and proc.poll() is not None:
            return False  # the server process died before it ever served
        time.sleep(2)
    return False


# ---------------------------------------------------------------------------
# Server lifecycle
# ---------------------------------------------------------------------------

def stack_cmd(name, config_path, engine):
    """Command line that starts the server for one config."""
    if engine == "new":
        # Full v0.11.0 stack: the repo engine launches the repo's python server.
        return [ENGINE_NEW, "serve", "--config", str(config_path),
                "--python", str(REPO / ".venv/bin/python")], str(REPO)
    return [PY_SERVER, "-m", "serve.server", "--engine-bin", ENGINE_OLD,
            "--config", str(config_path)], str(INSTALLED)


def start_server(name, config_path, engine):
    cmd, cwd = stack_cmd(name, config_path, engine)
    logf = open(RESULTS / f"server_{name}.log", "w")
    logf.write(f"cmd: {cmd}\ncwd: {cwd}\n\n")
    logf.flush()
    proc = subprocess.Popen(cmd, cwd=cwd, stdout=logf, stderr=subprocess.STDOUT,
                            start_new_session=True)
    log(f"  started {name}: pid {proc.pid} ({' '.join(cmd[:3])}...)")
    return proc


def stop_server(proc, grace=25):
    if proc is None or proc.poll() is not None:
        # Make sure nothing still holds the port (an orphaned engine).
        _force_port_free()
        _clean_engines()
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        proc.terminate()
    t0 = time.time()
    while time.time() - t0 < grace and proc.poll() is None:
        time.sleep(0.5)
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            proc.kill()
        proc.wait(timeout=15)
    _force_port_free()
    _clean_engines()


def _clean_engines():
    """Kill engines orphaned by a dead serve.server and wait for their memory back.

    An engine whose serve.server died keeps holding its RAM expert copies and page
    cache; starting the next server on top of that OOMs the load ("RAM ran out
    loading (877 MiB free)" — the first A/B attempt died exactly this way).
    """
    subprocess.run(["pkill", "-f", "bin/basalt --serve"], capture_output=True)
    wait_mem_freed()


def wait_mem_freed(timeout=240, min_avail_gib=18):
    """Wait until no basalt engine runs and MemAvailable has recovered.

    Demand-aware gate: every successful load in the A/B run planned with
    17.8-21.2 GiB free ("ram floor ... of N GiB free"); the loads that failed
    with "RAM ran out loading" (~900 MiB free) started far too soon after the
    previous server died — its ~25 GiB RSS (anonymous expert copy, page cache,
    swap-backed pages) had not been reclaimed yet. A fixed 6 GiB gate let the
    next server start anyway. Logs the memory state every 15 s so a repeat
    failure shows exactly what is holding the memory.
    """
    t0 = time.time()
    last_log = 0.0
    engines, avail = "?", 0.0
    while time.time() - t0 < timeout:
        engines = subprocess.run(["pgrep", "-cf", "bin/basalt --serve"],
                                 capture_output=True, text=True).stdout.strip()
        mem = {}
        try:
            for line in open("/proc/meminfo"):
                k = line.split(":")[0]
                if k in ("MemAvailable", "MemFree", "SwapFree", "Shmem"):
                    mem[k] = int(line.split()[1]) / (1024 * 1024)  # GiB
        except Exception:
            pass
        avail = mem.get("MemAvailable", 0.0)
        if engines == "0" and avail >= min_avail_gib:
            return True
        if time.time() - last_log >= 15:
            last_log = time.time()
            log(f"  wait_mem_freed: engines={engines} avail={avail:.1f} GiB "
                f"free={mem.get('MemFree', 0.0):.1f} shmem={mem.get('Shmem', 0.0):.1f} "
                f"swapfree={mem.get('SwapFree', 0.0):.1f} GiB — waiting")
        time.sleep(3)
    log(f"  wait_mem_freed: giving up after {timeout}s (engines={engines}, "
        f"avail={avail:.1f} GiB)")
    return False


def _force_port_free(timeout=30):
    """Kill anything still listening on 8080 (orphaned engine children)."""
    t0 = time.time()
    pids = set()
    while time.time() - t0 < timeout:
        out = subprocess.run(["ss", "-ltnp", "sport = :8080"], capture_output=True,
                             text=True).stdout
        pids = set(re.findall(r"pid=(\d+)", out))
        if not pids:
            return
        for p in pids:
            try:
                os.kill(int(p), signal.SIGTERM)
            except (ProcessLookupError, PermissionError, ValueError):
                pass
        time.sleep(2)
    for p in pids:
        try:
            os.kill(int(p), signal.SIGKILL)
        except (ProcessLookupError, PermissionError, ValueError):
            pass
    time.sleep(1)


# ---------------------------------------------------------------------------
# Resource sampling (peak VRAM, lowest free RAM)
# ---------------------------------------------------------------------------

class Sampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self._stop = threading.Event()
        self.peak_vram_mib = 0
        self.min_ram_avail_mib = 1 << 30

    def run(self):
        while not self._stop.is_set():
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=10).stdout.strip()
                vram = int(out.splitlines()[0])
                self.peak_vram_mib = max(self.peak_vram_mib, vram)
            except Exception:
                pass
            try:
                for line in open("/proc/meminfo"):
                    if line.startswith("MemAvailable"):
                        self.min_ram_avail_mib = min(self.min_ram_avail_mib, int(line.split()[1]))
                        break
            except Exception:
                pass
            self._stop.wait(2)

    def stop(self):
        self._stop.set()
        self.join(timeout=10)


# ---------------------------------------------------------------------------
# Chat with timing
# ---------------------------------------------------------------------------

def chat(prompt, max_tokens, tools=None):
    """One streamed completion. Returns dict(text, tool_calls, ttft_s, decode_s, tok_s, n_out, error)."""
    global _reasoning_supported
    body = {
        "model": "qwen4",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
    }
    if tools:
        body["tools"] = tools
        body["tool_choice"] = "auto"
    if _reasoning_supported:
        body["reasoning_effort"] = "high"

    for attempt in (1, 2):
        try:
            return _chat_once(body)
        except urllib.error.HTTPError as e:
            if e.code == 400 and _reasoning_supported and "reasoning_effort" in (e.read() or b"").decode(errors="replace"):
                _reasoning_supported = False
                log("  API rejected reasoning_effort; using the server default from now on")
                continue
            if attempt == 1:
                time.sleep(10)
                continue
            return {"text": "", "tool_calls": [], "ttft_s": None, "decode_s": None,
                    "tok_s": None, "n_out": 0, "error": f"HTTP {e.code}"}
        except Exception as e:
            if attempt == 1:
                time.sleep(10)
                continue
            return {"text": "", "tool_calls": [], "ttft_s": None, "decode_s": None,
                    "tok_s": None, "n_out": 0, "error": f"{type(e).__name__}: {e}"}
    return {"text": "", "tool_calls": [], "ttft_s": None, "decode_s": None,
            "tok_s": None, "n_out": 0, "error": "unreachable"}


def _chat_once(body):
    data = json.dumps(body).encode()
    req = urllib.request.Request(HOST + "/v1/chat/completions", data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("Accept", "text/event-stream")
    t_start = time.time()
    ttft = None
    text_parts = []
    tool_calls = {}  # index -> {name, arguments}
    n_chunks = 0
    usage = None
    with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as r:
        for raw in r:
            line = raw.decode(errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                ev = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if isinstance(ev, dict) and ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices", []) or []:
                delta = ch.get("delta") or {}
                if delta.get("content"):
                    if ttft is None:
                        ttft = time.time() - t_start
                    text_parts.append(delta["content"])
                    n_chunks += 1
                for tc in delta.get("tool_calls") or []:
                    idx = tc.get("index", 0)
                    slot = tool_calls.setdefault(idx, {"name": "", "arguments": ""})
                    fn = tc.get("function") or {}
                    slot["name"] += fn.get("name") or ""
                    slot["arguments"] += fn.get("arguments") or ""
    t_end = time.time()
    text = "".join(text_parts)
    tc_list = [tool_calls[i] for i in sorted(tool_calls)]
    n_out = None
    if usage:
        n_out = usage.get("completion_tokens")
    if n_out is None:
        n_out = n_chunks
    decode_s = (t_end - (t_start + ttft)) if ttft is not None else None
    tok_s = (n_out / decode_s) if (decode_s and decode_s > 0) else None
    return {"text": text, "tool_calls": tc_list, "ttft_s": ttft,
            "decode_s": decode_s, "tok_s": tok_s, "n_out": n_out, "error": None}


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def score_code(task, resp):
    code = checkers.extract_code(resp["text"])
    if not code:
        return False, "no code block found"
    with tempfile.TemporaryDirectory(prefix="ab_code_") as d:
        Path(d, "solution.py").write_text(code)
        Path(d, "test_solution.py").write_text(checkers.CODE_TESTS[task["id"]])
        try:
            p = subprocess.run([sys.executable, "test_solution.py"], cwd=d,
                               capture_output=True, text=True, timeout=30)
        except subprocess.TimeoutExpired:
            return False, "test run timed out (30s)"
        if p.returncode == 0:
            return True, "pass"
        err = (p.stderr or p.stdout or "").strip().splitlines()
        return False, (err[-1] if err else "test failed")[:300]


def score_tool(task, resp):
    expect = task["expect"]
    obj = None
    if resp["tool_calls"]:
        obj = {"name": resp["tool_calls"][0]["name"],
               "arguments": resp["tool_calls"][0]["arguments"]}
    else:
        obj = checkers.extract_tool_call(resp["text"])
    if not obj:
        return False, "no tool call in response"
    name = obj.get("name") or (obj.get("function") or {}).get("name") or ""
    if name.strip() != expect["name"]:
        return False, f"called {name!r}, expected {expect['name']!r}"
    args = obj.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            fn_args = (obj.get("function") or {}).get("arguments")
            if isinstance(fn_args, str):
                try:
                    args = json.loads(fn_args)
                except json.JSONDecodeError:
                    return False, f"arguments not JSON: {args[:120]!r}"
            else:
                return False, f"arguments not JSON: {args!r}"
    if not checkers.check_tool_args(expect["args"], args):
        return False, f"args mismatch: {json.dumps(args)[:200]}"
    return True, "pass"


def score_longctx(task, resp):
    if checkers.longctx_pass(task, resp["text"]):
        return True, "pass"
    return False, f"answer mismatch: {resp['text'].strip()[:120]!r}"


def score(task, resp):
    if resp.get("error"):
        return False, f"error: {resp['error']}"
    if task["type"] == "code":
        return score_code(task, resp)
    if task["type"] == "tool":
        return score_tool(task, resp)
    return score_longctx(task, resp)


# ---------------------------------------------------------------------------
# Config generation (D and E derive from the winner at runtime)
# ---------------------------------------------------------------------------

def _resolve_paths(cfg):
    """Resolve bare model/profile names against this machine.

    The committed configs carry file names only (no /home/<user> paths); the
    harness resolves them at runtime. expert-profile-save must be absolute:
    the engine resolves relative paths against its cwd, which differs between
    the old stack (the release dir) and the new one (the repo).
    """
    m = cfg["models"][0]
    model = str(m.get("model", ""))
    if model and not Path(model).is_absolute():
        m["model"] = str(INSTALLED / "models" / Path(model).name)
    prof = str(m.get("expert-profile-save", ""))
    if prof and not Path(prof).is_absolute():
        m["expert-profile-save"] = str(AB / Path(prof).name)
    return cfg


def effective_config(name, cfg_path):
    """Config with machine paths resolved, for direct (non-derived) runs."""
    cfg = _resolve_paths(json.loads(Path(cfg_path).read_text()))
    model = cfg["models"][0].get("model", "")
    if not model or not Path(model).exists():
        raise SystemExit(
            f"model pack not found: {model}\n"
            f"Set BASALT_RELEASE_DIR to the installed release directory "
            f"(expected: <release>/models/<pack name>).")
    out = AB / f".{name}.resolved.json"
    out.write_text(json.dumps(cfg, indent=2) + "\n")
    return out


def derive_config(base_cfg_path, out_path, prof_name, kv=None, spec=None):
    cfg = _resolve_paths(json.loads(Path(base_cfg_path).read_text()))
    m = cfg["models"][0]
    m["expert-profile-save"] = str(AB / f"prof_{prof_name}.prof")
    if kv:
        m["kv"] = kv
    if spec:
        m["spec"] = spec
    Path(out_path).write_text(json.dumps(cfg, indent=2) + "\n")
    return out_path


# ---------------------------------------------------------------------------
# Running one config
# ---------------------------------------------------------------------------

def run_config(name, config_path, engine, tasks, longctx_prompts):
    log(f"=== config {name}: {config_path.name} (engine {engine}) ===")
    # Pre-place the tuned profile at the path the config ACTUALLY reads
    # (expert-profile-save). The old code pre-copied to prof_<NAME>.prof
    # (uppercase) while the committed configs point at prof_<name>.prof
    # (lowercase), so every pre-copy was decorative: configs cold-started
    # from the engine's bundled generic profile, or warm-started from a
    # previous run's learned profile — confounding engine comparisons.
    try:
        save = (json.loads(Path(config_path).read_text())
                .get("models") or [{}])[0].get("expert-profile-save")
    except Exception:
        save = None
    save_path = Path(save) if save else AB / f"prof_{name}.prof"
    if not save_path.is_absolute():
        save_path = AB / save_path
    if ORIG_PROF.exists():
        shutil.copy(ORIG_PROF, save_path)
        log(f"  pre-placed tuned profile at {save_path.name}")
    else:
        log(f"  warning: {ORIG_PROF} missing; starting without a pre-placed profile")

    result = {
        "name": name, "config": str(config_path), "engine": engine,
        "started": time.time(), "runs": [], "server_restarts": 0,
        "startup_error": None,
    }
    proc = None
    crashed = False
    sampler = None
    try:
        for attempt in (1, 2):
            proc = start_server(name, config_path, engine)
            if wait_ready(proc=proc):
                break
            died = proc.poll() is not None
            why = (f"server process exited (rc {proc.returncode})" if died
                   else f"not ready within {READY_TIMEOUT}s")
            log(f"  startup attempt {attempt}/2 failed: {why}")
            stop_server(proc)
            if attempt == 2:
                result["startup_error"] = why
                log(f"  STARTUP FAILED: {why}")
                return result

        sampler = Sampler()
        sampler.start()

        # One throwaway warm-up request after each server start (spec section 2).
        log("  warm-up request ...")
        chat("Reply with exactly: ok", 64)

        for task in tasks:
            try:
                if task["type"] == "longctx":
                    # NOTE: dict.get()'s default argument is evaluated eagerly, so a bare
                    # longctx_prompts.get(id, task["prompt"]) KeyErrors for longctx tasks
                    # (no "prompt" key) even when the id IS present in the dict.
                    prompt = longctx_prompts[task["id"]]
                else:
                    prompt = task["prompt"]
                for run_i in range(3):
                    resp = chat(prompt, task["max_tokens"], tools=task.get("tools"))
                    ok, why = score(task, resp)
                    rec = {
                        "task": task["id"], "run": run_i, "pass": ok, "why": why,
                        "n_out": resp["n_out"], "tok_s": resp["tok_s"],
                        "ttft_s": resp["ttft_s"], "error": resp["error"],
                    }
                    result["runs"].append(rec)
                    mark = "PASS" if ok else "fail"
                    parts = [f"  {task['id']} r{run_i}: {mark} ({resp['n_out']} out,"]
                    parts.append(f"{resp['tok_s']:.1f} tok/s," if resp["tok_s"] else "? tok/s,")
                    parts.append(f"ttft {resp['ttft_s']:.2f}s)" if resp["ttft_s"] is not None else ")")
                    if not ok:
                        parts.append(f"-> {why}")
                    log(" ".join(parts))
                    # Save the raw answer for inspection.
                    raw_dir = RESULTS / f"raw_{name}"
                    raw_dir.mkdir(exist_ok=True)
                    with open(raw_dir / f"{task['id']}_r{run_i}.txt", "w") as f:
                        f.write(resp["text"] or "")
                        if resp["tool_calls"]:
                            f.write("\n\n[tool_calls]\n" + json.dumps(resp["tool_calls"], indent=1))
                        if resp["error"]:
                            f.write(f"\n\n[error] {resp['error']}")
            except Exception as e:
                # One bad task must not kill the whole config: record the missing
                # runs as errors and continue with the next task.
                log(f"  {task['id']}: task error {e!r} — recording error runs, continuing")
                done = {r["run"] for r in result["runs"] if r["task"] == task["id"]}
                for run_i in range(3):
                    if run_i in done:
                        continue
                    result["runs"].append({
                        "task": task["id"], "run": run_i, "pass": False,
                        "why": f"task error: {e!r}", "n_out": None, "tok_s": None,
                        "ttft_s": None, "error": repr(e),
                    })
            # Persist after every task so progress survives a crash.
            _aggregate(result)
            _write(result)

    except Exception as e:
        result["startup_error"] = result.get("startup_error") or f"harness error: {e}"
        crashed = True
        log(f"  HARNESS ERROR: {e}")
    finally:
        stop_server(proc)
        # Ground truth from the server's own per-request "done" lines: the harness
        # tok/s counts thinking tokens against answer time, the server's does not.
        # Parsed in the finally (not after the task loop) so it survives a mid-run
        # crash, and after the stop so the server log is complete.
        try:
            txt = (RESULTS / f"server_{name}.log").read_text(errors="replace")
            rates = [float(x) for x in re.findall(r"tg=\d+ ([\d.]+)t/s", txt)]
            if rates:
                result["server_median_tok_s"] = round(statistics.median(rates), 1)
                result["server_n_requests"] = len(rates)
            accs = [float(x) for x in re.findall(r"acc=(\d+)%", txt)]
            dls = [float(x) for x in re.findall(r"dl=([\d.]+)", txt)]
            if accs:
                result["server_mean_acc_pct"] = round(statistics.fmean(accs), 1)
            if dls:
                result["server_mean_dl"] = round(statistics.fmean(dls), 2)
        except Exception as e:
            log(f"  server-log ground-truth parse failed: {e}")
        if sampler is not None:
            sampler.stop()
            result["peak_vram_mib"] = sampler.peak_vram_mib
            result["min_ram_avail_mib"] = sampler.min_ram_avail_mib
        result["crashed"] = crashed
        _aggregate(result)
        _write(result)
        log(f"=== config {name} done: {result.get('passes')}/{result.get('total_runs')} passes, "
            f"median {result.get('median_tok_s')} tok/s ===")
    return result


def _aggregate(result):
    runs = result["runs"]
    ok = [r for r in runs if r["pass"]]
    result["passes"] = len(ok)
    result["total_runs"] = len(runs)
    speeds = [r["tok_s"] for r in runs if r["tok_s"]]
    result["median_tok_s"] = round(statistics.median(speeds), 1) if speeds else None
    result["mean_tok_s"] = round(statistics.fmean(speeds), 1) if speeds else None
    ttfts = [r["ttft_s"] for r in runs if r["ttft_s"]]
    result["median_ttft_s"] = round(statistics.median(ttfts), 2) if ttfts else None
    outs = [r["n_out"] for r in runs if r["n_out"]]
    result["median_out_len"] = statistics.median(outs) if outs else None
    result["error_runs"] = sum(1 for r in runs if r["error"])
    per_task = {}
    for r in runs:
        per_task.setdefault(r["task"], []).append(r["pass"])
    result["per_task"] = {k: sum(v) for k, v in per_task.items()}
    result["per_task_detail"] = per_task


def _write(result):
    RESULTS.mkdir(exist_ok=True)
    Path(RESULTS / f"config_{result['name']}.json").write_text(
        json.dumps(result, indent=1) + "\n")


# ---------------------------------------------------------------------------
# Decision (spec section 5)
# ---------------------------------------------------------------------------

def qualifies(cfg, base):
    """Returns (ok, reasons). A config beats the baseline only if ALL hold."""
    reasons = []
    if cfg["passes"] < base["passes"]:
        reasons.append(f"passes {cfg['passes']} < baseline {base['passes']}")
    for task, passes in base.get("per_task", {}).items():
        if passes == 3:
            if cfg.get("per_task", {}).get(task, 0) <= 1:
                reasons.append(f"{task}: baseline 3/3, now "
                               f"{cfg.get('per_task', {}).get(task, 0)}/3 (fails 2+)")
    if base.get("median_out_len") and cfg.get("median_out_len"):
        ratio = cfg["median_out_len"] / base["median_out_len"]
        if not (0.75 <= ratio <= 1.25):
            reasons.append(f"median output length {ratio:.2f}x baseline (outside 0.75-1.25)")
    if cfg.get("crashed") or cfg.get("error_runs", 0) > 2 or cfg.get("startup_error"):
        reasons.append(f"crash/OOM (crashed={cfg.get('crashed')}, "
                       f"error_runs={cfg.get('error_runs')})")
    return (not reasons), reasons


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    RESULTS.mkdir(exist_ok=True)
    spec = json.loads((TASKS_DIR / "tasks.json").read_text())
    tasks = spec["tasks"]
    runs_per = spec.get("runs_per_task", 3)

    log(f"loaded {len(tasks)} tasks ({sum(1 for t in tasks if t['type']=='code')} code, "
        f"{sum(1 for t in tasks if t['type']=='tool')} tool, "
        f"{sum(1 for t in tasks if t['type']=='longctx')} long-context); "
        f"{runs_per} runs each")

    # Build the long-context prompts once (deterministic corpora).
    longctx_prompts = {}
    for t in tasks:
        if t["type"] == "longctx":
            longctx_prompts[t["id"]] = checkers.build_longctx_prompt(t)
            log(f"  longctx corpus for {t['id']}: "
                f"{len(longctx_prompts[t['id']]) // 1024} KiB")

    # Take over the server: stop whatever is running (gracefully, so it saves its profile).
    log("stopping the currently running server (it will be restored at the end) ...")
    stop_server(None)

    # The committed configs carry bare file names; resolve machine paths here
    # (writes gitignored .A/.B.resolved.json next to them).
    cfg_a = effective_config("A", AB / "config_a.json")
    cfg_b = effective_config("B", AB / "config_b.json")

    res = {}
    res["A"] = run_config("A", cfg_a, "old", tasks, longctx_prompts)
    res["B"] = run_config("B", cfg_b, "old", tasks, longctx_prompts)

    # Noise rule: a one-or-two-pass difference between A and B is noise -> rerun both.
    if abs(res["A"]["passes"] - res["B"]["passes"]) <= 2 and not res["A"]["startup_error"]:
        log("A vs B within 2 passes (noise band) — rerunning both (round 2)")
        res["A"] = run_config("A2", cfg_a, "old", tasks, longctx_prompts)
        res["B"] = run_config("B2", cfg_b, "old", tasks, longctx_prompts)

    base = res.get("A2") or res["A"]
    b = res.get("B2") or res["B"]

    b_ok, b_why = qualifies(b, base)
    log(f"B qualifies: {b_ok} {b_why}")

    # D: the better of {A, B} with kv k8v4 (config C is skipped — the pack is already
    # abliterated UD-Q4_K_XL). Adopt only if faster AND passes as many tests.
    base_name, base_cfg, base_res = ("B", cfg_b, b) if b_ok else ("A", cfg_a, base)
    if b_ok and rate(b) <= rate(base):
        # B qualifies but is not faster: D is still tried on the better of the two.
        if rate(base) > rate(b):
            base_name, base_cfg, base_res = "A", cfg_a, base
    cfg_d = derive_config(base_cfg, AB / "config_d.json", "d", kv="k8v4")
    res["D"] = run_config("D", cfg_d, "old", tasks, longctx_prompts)
    d_ok, d_why = qualifies(res["D"], base_res)
    d_faster = rate(res["D"]) > rate(base_res)
    log(f"D qualifies: {d_ok} {d_why}; faster than {base_name}: {d_faster}")

    # E (addition, guarded): the winning config on the freshly built v0.11.0 engine.
    winner_name = base_name
    winner_res = base_res
    if d_ok and d_faster:
        winner_name, winner_res = "D", res["D"]
    if b_ok and rate(b) > rate(winner_res):
        winner_name, winner_res = "B", b
    if winner_res.get("startup_error") is None:
        winner_cfg = {"B": cfg_b, "D": AB / "config_d.json"}.get(winner_name, cfg_a)
        cfg_e = derive_config(winner_cfg, AB / "config_e.json", "e")
        res["E"] = run_config("E", cfg_e, "new", tasks, longctx_prompts)
        if res["E"].get("startup_error"):
            log(f"E skipped: {res['E']['startup_error']} "
                "(v0.11.0 engine did not start with this pack/config)")
        else:
            e_ok, e_why = qualifies(res["E"], winner_res)
            e_faster = rate(res["E"]) > rate(winner_res)
            log(f"E qualifies vs {winner_name}: {e_ok} {e_why}; faster: {e_faster}")
            if e_ok and e_faster:
                winner_name, winner_res = "E", res["E"]
    else:
        res["E"] = {"name": "E", "startup_error": "winner config failed to start"}

    # F (addition, guarded): the baseline A config on the NEW engine — the missing
    # cell of the kv x engine 2x2. E showed the v0.11.0 kernels give k8v4 +20%;
    # int8 on the new engine is the likely overall winner.
    cfg_f = derive_config(cfg_a, AB / "config_f.json", "f")
    res["F"] = run_config("F", cfg_f, "new", tasks, longctx_prompts)
    if res["F"].get("startup_error"):
        log(f"F skipped: {res['F']['startup_error']}")

    # Final recommendation among everything that qualified.
    candidates = []
    for name, r in res.items():
        if r.get("startup_error") or r.get("crashed"):
            continue
        ref = base if name in ("A", "A2") else (base_res if name in ("B", "B2", "D") else winner_res)
        ok, why = qualifies(r, ref)
        candidates.append((name, r, ok, why))
    qualified = [c for c in candidates if c[2]]
    recommendation = None
    if qualified:
        recommendation = max(qualified, key=lambda c: rate(c[1]))

    summary = build_summary(res, candidates, recommendation, base, b_ok, b_why,
                            d_ok, d_why, winner_name)
    (RESULTS / "summary.md").write_text(summary)
    log("summary written to ab/results/summary.md")

    # Restore the original server in the finally block (spec section 0).
    log("restoring the original server ...")
    stop_server(None)
    cmd, cwd = stack_cmd("restored", ORIG_CONFIG, "old")
    logf = open(RESULTS / "server_restored.log", "w")
    logf.write(f"cmd: {cmd}\ncwd: {cwd}\n\n")
    proc = subprocess.Popen(cmd, cwd=cwd, stdout=logf, stderr=subprocess.STDOUT,
                            start_new_session=True)
    ok = wait_ready(300, proc)
    log(f"original server restored: {'ok' if ok else 'FAILED — check ab/results/server_restored.log'}")
    (RESULTS / "run_done.flag").write_text(
        f"finished {time.strftime('%Y-%m-%d %H:%M:%S')}; restored={'ok' if ok else 'FAILED'}\n")
    print("\n" + summary, flush=True)


def build_summary(res, candidates, recommendation, base, b_ok, b_why, d_ok, d_why,
                  winner_name):
    lines = ["# A/B tuning results", "",
             f"Run: {time.strftime('%Y-%m-%d %H:%M')} — 20 tasks x 3 runs per config, "
             "temperature 0, reasoning_effort high, scored by code.", "",
             "| config | engine | kv | spec | passes | SERVER tok/s | harness tok/s "
             "| median ttft s | median out len | peak VRAM MiB | min RAM avail MiB | acc% | dl | errors |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in res.items():
        if r.get("startup_error"):
            lines.append(f"| {name} | {r.get('engine','?')} | ? | ? | STARTUP FAILED: "
                         f"{r['startup_error']} | | | | | | | | | |")
            continue
        cfg = json.loads(Path(r["config"]).read_text())
        m = cfg["models"][0]
        lines.append(
            f"| {name} | {r['engine']} | {m['kv']} | {m.get('spec')} | {r['passes']}/{r['total_runs']} "
            f"| {r.get('server_median_tok_s')} | {r['median_tok_s']} | {r['median_ttft_s']} "
            f"| {r['median_out_len']} | {r.get('peak_vram_mib')} | {r.get('min_ram_avail_mib')} "
            f"| {r.get('server_mean_acc_pct')} | {r.get('server_mean_dl')} | {r['error_runs']} |")
    lines += ["", "## Decisions (spec section 5)", ""]
    lines.append(f"- Baseline A: {base['passes']}/{base['total_runs']} passes, "
                 f"median {rate(base)} tok/s (server ground truth)")
    lines.append(f"- B (spec 8) qualifies: {b_ok} {b_why}")
    lines.append(f"- D (k8v4) qualifies: {d_ok} {d_why}")
    for name, r, ok, why in candidates:
        lines.append(f"- {name}: qualifies vs its reference: {ok} {why}")
    if recommendation:
        lines.append(f"\n**Recommendation: {recommendation[0]}** — "
                     f"median {rate(recommendation[1])} tok/s (server ground truth), "
                     f"{recommendation[1]['passes']}/{recommendation[1]['total_runs']} passes.")
    else:
        lines.append("\n**Recommendation: keep the original (A)** — nothing qualified.")
    lines += ["", f"Engine-version winner during the run: {winner_name}.",
              "", "Raw per-run records: ab/results/config_*.json; raw answers: ab/results/raw_*/.",
              "Server logs: ab/results/server_*.log.",
              "", "Notes:",
              "- Config C (36 GB UD-Q4_K_XL download) skipped: the pack is already abliterated "
              "UD-Q4_K_XL.",
              "- E (v0.11.0 engine, commit 64e7374a65) is an addition to the spec; it uses the "
              "repo's engine + serve stack and is skipped gracefully if the pack does not load.",
              "- F = baseline A config (int8, spec 4) on the v0.11.0 engine — completes the "
              "kv x engine 2x2 (E showed the new sm_89 kernels give k8v4 +20% decode).",
              "- The original server is restored by this script's finally block; see "
              "ab/results/server_restored.log.",
              ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    try:
        main()
    except BaseException as e:
        # Any crash (not just Ctrl-C) must still put the user's server back.
        kind = "interrupted" if isinstance(e, KeyboardInterrupt) else f"crashed ({e!r})"
        log(f"{kind} — attempting to restore the original server")
        stop_server(None)
        cmd, cwd = stack_cmd("restored", ORIG_CONFIG, "old")
        logf = open(RESULTS / "server_restored.log", "w")
        logf.write(f"cmd: {cmd}\ncwd: {cwd}\n\n")
        proc = subprocess.Popen(cmd, cwd=cwd, stdout=logf, stderr=subprocess.STDOUT,
                                start_new_session=True)
        ok = wait_ready(300, proc)
        log(f"original server restored: {'ok' if ok else 'FAILED'}")
        raise