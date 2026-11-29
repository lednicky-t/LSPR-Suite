"""Progress, ETA and pause / stop for `run_tests_per_file.py`, with no Qt, so it can be tested and the window (`test_monitor.py`) stays thin.

How the three programs fit together::

    run_tests_per_file.py  --writes-->  progress.json   --read by-->  test_monitor.py (the window)
            ^                                                               |
            +-----------------------  control.txt  <--- writes "pause" / "run" / "stop"

* The runner writes `progress.json` after every file that starts or ends (and every 2 s as a heartbeat), only when it is given `--progress-file` or
  `--gui`. Normal and CI runs write nothing.
* The window never talks to the runner directly: it reads that file and writes one word into `control.txt`. So it can watch a run that was started from
  a terminal (or by Claude), and a window that crashes cannot hurt the tests.
* **Pause is soft**: the files already running finish, no new file starts until "run" is written. Nothing is frozen, so the per-file time limit and the
  timings stay meaningful. **Stop** ends the running test processes at once and keeps the results so far.

ETA: `.test_timings.json` (git-ignored, next to the repo root) remembers how long each file took last time. The ETA is the expected time of the files
still to do, scaled by how much slower or faster this run is than the remembered times so far, divided by the number of files that run at once. A file
with no remembered time counts as the average. The retry-alone phase at the end is not predicted.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

RUN_DIR = Path(tempfile.gettempdir()) / "lspr_test_run"
PROGRESS_FILE = RUN_DIR / "progress.json"
CONTROL_FILE = RUN_DIR / "control.txt"
MONITOR_PID_FILE = RUN_DIR / "monitor.pid"
HISTORY_FILE = Path(__file__).resolve().parents[1] / ".test_timings.json"

SCHEMA = 1
FALLBACK_SECONDS = 20.0  # a file with no remembered time, in a run with nothing finished yet
SPEED_FACTOR_LIMITS = (0.5, 4.0)  # how far "this run is slower / faster than last time" may move the ETA
MIN_FILES_FOR_SPEED_FACTOR = 3
OUTPUT_LINES_KEPT = 60  # per file that did not pass: enough to see what went wrong in the window
HEARTBEAT_S = 2.0
STALE_AFTER_S = 15.0  # a "running" file older than this, with a dead runner, means the runner died without saying so

TERMINAL_STATES = ("finished", "stopped", "aborted")
NOT_FAILURES = ("ok",)
STOPPED_STATUSES = ("STOPPED", "NOT RUN")


# ---------------------------------------------------------------- files

def write_json_atomically(path: Path, data: object) -> None:
    """Write so that a reader never sees half a file (write beside it, then replace). Windows refuses the replace while a reader has the file open, so retry briefly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data), encoding="utf-8")
    for attempt in range(8):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(0.05)


def read_json(path: Path) -> dict | None:
    """The file's content, or None when it is missing or being replaced right now (the caller just asks again on its next tick)."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def load_history(path: Path = HISTORY_FILE) -> dict[str, float]:
    data = read_json(path)
    if not isinstance(data, dict):
        return {}
    return {name: float(seconds) for name, seconds in data.items() if isinstance(seconds, (int, float)) and seconds > 0}


def update_history(results: dict[str, float], path: Path = HISTORY_FILE) -> None:
    """Blend this run's times of the files that passed into the remembered ones (half old, half new: one slow run, with the machine busy, does not ruin the next ETA)."""
    history = load_history(path)
    for name, seconds in results.items():
        history[name] = round(0.5 * history[name] + 0.5 * seconds, 2) if name in history else round(seconds, 2)
    write_json_atomically(path, history)


# ---------------------------------------------------------------- ETA

@dataclass(frozen=True)
class Estimate:
    eta_s: float  # seconds until the parallel phase is done
    factor: float  # this run's speed against the remembered times (1.0 = same, 2.0 = twice as slow)
    basis: str  # "past timings" | "average so far" | "no data"


def estimate_remaining(
    expected: dict[str, float],
    finished: dict[str, float],
    running_elapsed: dict[str, float],
    unstarted: list[str],
    jobs: int,
) -> Estimate:
    """Time until the last file ends. All times in seconds.

    *expected*: remembered seconds per file (may be empty). *finished*: seconds each finished file took. *running_elapsed*: how long each running file has run.
    *unstarted*: files not begun. The result is at least as long as the longest single file still to do, because the files cannot be shared between cores."""
    known = [name for name in finished if name in expected]
    expected_sum = sum(expected[name] for name in known)
    factor = 1.0
    if len(known) >= MIN_FILES_FOR_SPEED_FACTOR and expected_sum > 0:
        factor = min(max(sum(finished[name] for name in known) / expected_sum, SPEED_FACTOR_LIMITS[0]), SPEED_FACTOR_LIMITS[1])
    if expected:
        default = sum(expected.values()) / len(expected)
        basis = "past timings"
    elif finished:
        default = sum(finished.values()) / len(finished)
        basis = "average so far"
    else:
        default = FALLBACK_SECONDS
        basis = "no data"
    remaining: list[float] = []
    for name in unstarted:
        remaining.append(expected.get(name, default) * factor)
    for name, elapsed in running_elapsed.items():
        guess = expected.get(name, default) * factor
        remaining.append(guess - elapsed if guess > elapsed else 0.25 * guess)  # already over its time: assume a quarter of it is left
    if not remaining:
        return Estimate(0.0, factor, basis)
    return Estimate(max(sum(remaining) / max(jobs, 1), max(remaining)), factor, basis)


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    total = int(round(max(seconds, 0.0)))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


# ---------------------------------------------------------------- the writer (runner side)

class ProgressWriter:
    """Keeps the picture of a run and writes it to `progress.json` whenever it changes. Safe to call from the worker threads."""

    def __init__(self, path: Path, files: list[str], jobs: int, pattern: str, expected: dict[str, float], pid: int | None = None) -> None:
        self._path = path
        self._lock = threading.Lock()
        self._warned = False
        now = time.time()
        self._data: dict = {
            "schema": SCHEMA, "run_id": f"{now:.3f}", "pid": pid if pid is not None else os.getpid(), "state": "running", "phase": "parallel",
            "pattern": pattern, "jobs": jobs, "total": len(files), "files": files, "expected": {n: expected[n] for n in files if n in expected},
            "started": now, "updated": now, "ended": None, "running": {}, "finished": {},
        }
        self._write()

    def file_started(self, name: str) -> None:
        with self._lock:
            self._data["running"][name] = time.time()
            self._write_locked()

    def file_finished(self, name: str, status: str, seconds: float, tests: int, skipped: int, output: str = "", first_status: str | None = None) -> None:
        """*first_status*: set when this is the retry of a file that did not pass the first time (what went wrong then is in *output* of the first run, kept by the caller)."""
        entry = {"status": status, "seconds": round(seconds, 2), "tests": tests, "skipped": skipped, "first_status": first_status}
        if status not in NOT_FAILURES or first_status:
            entry["output"] = "\n".join(output.splitlines()[-OUTPUT_LINES_KEPT:])
        with self._lock:
            self._data["running"].pop(name, None)
            self._data["finished"][name] = entry
            self._write_locked()

    def set_phase(self, phase: str) -> None:
        with self._lock:
            self._data["phase"] = phase
            self._write_locked()

    def set_state(self, state: str) -> None:
        with self._lock:
            if self._data["state"] != state:
                self._data["state"] = state
                self._write_locked()

    def running_count(self) -> int:
        with self._lock:
            return len(self._data["running"])

    def heartbeat(self) -> None:
        with self._lock:
            self._write_locked()

    def finish(self, state: str) -> None:
        with self._lock:
            self._data["state"] = state
            self._data["running"] = {}
            self._data["ended"] = time.time()
            self._write_locked()

    def _write(self) -> None:
        with self._lock:
            self._write_locked()

    def _write_locked(self) -> None:
        self._data["updated"] = time.time()
        try:
            write_json_atomically(self._path, self._data)
        except OSError as exc:  # progress is a convenience: never let it stop a test run, but say so once
            if not self._warned:
                self._warned = True
                print(f"(progress file not written: {exc})", flush=True)


# ---------------------------------------------------------------- pause / stop (runner side)

class RunControl:
    """Reads the one-word `control.txt` ("pause", "run", "stop") and makes the runner obey it. `poll()` is called every few tenths of a second by a thread."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.Lock()
        self._processes: set = set()
        self.paused = False
        self.stopped = False
        write_text_file(path, "run")  # forget a command left over from an earlier run

    def poll(self) -> None:
        try:
            word = self._path.read_text(encoding="utf-8").strip().lower()
        except OSError:
            return
        if word == "stop" and not self.stopped:
            self.stopped = True
            self.paused = False
            self.kill_running()
        elif word == "pause":
            self.paused = True
        elif word == "run":
            self.paused = False

    def wait_if_paused(self) -> None:
        while self.paused and not self.stopped:
            time.sleep(0.2)

    def register(self, process) -> None:
        with self._lock:
            self._processes.add(process)

    def unregister(self, process) -> None:
        with self._lock:
            self._processes.discard(process)

    def kill_running(self) -> None:
        with self._lock:
            live = list(self._processes)
        for process in live:
            kill_process_tree(process)


def write_text_file(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def kill_process_tree(process) -> None:
    """End a test process and everything it started (pool workers would keep the output pipe open)."""
    try:
        import psutil
    except ImportError:  # pragma: no cover - a dependency of lspr-core
        psutil = None
    if psutil is not None:
        try:
            for child in psutil.Process(process.pid).children(recursive=True):
                child.kill()
        except psutil.Error:
            pass
    try:
        process.kill()
    except OSError:
        pass


def send_command(word: str, path: Path = CONTROL_FILE) -> None:
    """Window side: ask the runner to "pause", "run" or "stop"."""
    write_text_file(path, word)


def process_is_alive(pid: int | None) -> bool | None:
    """True / False, or None when it cannot be told (no psutil). A reused pid of another program can say True wrongly; the window also looks at the heartbeat."""
    if not pid:
        return False
    try:
        import psutil
    except ImportError:  # pragma: no cover - a dependency of lspr-core
        return None
    try:
        return psutil.pid_exists(pid) and psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.Error:
        return False


def monitor_is_running() -> bool:
    """Is a monitor window already open? (It writes its pid at start and removes it on close.) The runner opens one only if not."""
    try:
        pid = int(MONITOR_PID_FILE.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return False
    return bool(process_is_alive(pid))


# ---------------------------------------------------------------- what the window shows (window side)

@dataclass(frozen=True)
class Summary:
    state: str  # the runner's state, or "idle" / "lost" worked out from the file
    state_text: str
    done: int
    total: int
    tests: int
    skipped: int
    failed: int
    passed_alone: int
    running: list[tuple[str, float]]  # (file, seconds it has been running), longest first
    elapsed_s: float
    eta: Estimate | None
    finish_at: float | None  # epoch seconds
    jobs: int
    phase: str


def summarize(progress: dict | None, now: float, runner_alive: bool | None = None) -> Summary:
    """Everything the window shows, from one reading of `progress.json`. *runner_alive*: None when unknown (then only the heartbeat age decides)."""
    if not progress:
        return Summary("idle", "No run yet", 0, 0, 0, 0, 0, 0, [], 0.0, None, None, 0, "")
    finished: dict = progress.get("finished", {})
    running_started: dict = progress.get("running", {})
    total = int(progress.get("total", 0))
    jobs = int(progress.get("jobs", 1))
    state = progress.get("state", "running")
    updated = float(progress.get("updated", now))
    lost = state not in TERMINAL_STATES and (runner_alive is False or now - updated > STALE_AFTER_S and runner_alive is not True)
    if lost:
        state = "lost"
    ended = progress.get("ended")
    end_reference = float(ended) if ended else (updated if lost else now)
    elapsed = max(end_reference - float(progress.get("started", now)), 0.0)
    real = {name: entry for name, entry in finished.items() if entry.get("status") not in STOPPED_STATUSES}
    failed = sum(1 for entry in real.values() if entry["status"] not in NOT_FAILURES)
    passed_alone = sum(1 for entry in real.values() if entry["status"] in NOT_FAILURES and entry.get("first_status"))
    running = sorted(((name, now - started) for name, started in running_started.items()), key=lambda item: -item[1])
    eta = finish_at = None
    if state in ("running", "pausing", "paused", "stopping") and total:
        unstarted = [name for name in progress.get("files", []) if name not in finished and name not in running_started]
        eta = estimate_remaining(progress.get("expected", {}), {n: e["seconds"] for n, e in real.items()}, dict(running), unstarted, jobs)
        finish_at = now + eta.eta_s
    labels = {
        "running": "Running", "pausing": f"Pausing: waiting for {len(running)} running file(s) to end", "paused": "Paused", "stopping": "Stopping: ending the running files",
        "finished": "Finished" if not failed else f"Finished with {failed} file(s) not passing", "stopped": "Stopped (results so far are kept)",
        "aborted": "The runner was interrupted", "lost": "The runner stopped without finishing (killed or crashed)",
    }
    if progress.get("phase") == "retry" and state == "running":
        labels["running"] = "Running the failed files once more, alone"
    return Summary(
        state, labels.get(state, state), len(real), total, sum(int(e.get("tests", 0)) for e in real.values()), sum(int(e.get("skipped", 0)) for e in real.values()),
        failed, passed_alone, running, elapsed, eta, finish_at, jobs, progress.get("phase", ""),
    )
