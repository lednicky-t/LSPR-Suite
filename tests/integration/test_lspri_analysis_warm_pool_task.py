"""`ScanTask` and performance mode: the pool is started off the GUI thread, a mode chosen during a scan is applied when it ends, the pool is closed at quit
(`analysis/scan_task.py`, `scan_pool.py`; 2026-10-27; split from `test_lspri_analysis_warm_pool.py` on 2026-12-02 so that the two halves run side by side).

Real processes for the tests that are about the pool; a scan in normal mode that is only there to show which pool it used runs in this process
(`processes=1`: the numbers are the same at any worker count, `test_lspri_analysis_scan_task.py`).
"""

from __future__ import annotations

import sys
import time
import unittest
from unittest import mock

import numpy as np

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

from PyQt6 import QtWidgets  # noqa: E402

_APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

try:
    from lspr_core.perf import PerfPreferences, PerfRuntime, set_runtime
    from lspr_imaging_app.analysis.scan import scan_cubes
    from lspr_imaging_app.analysis.scan_pool import MODE_NORMAL, MODE_PERFORMANCE, WarmPool
    from lspr_imaging_app.analysis import scan_task
    from lspr_imaging_app.analysis.scan_task import ScanTask
    from tests.integration.test_lspri_analysis_warm_pool import _Dataset, _gone, _wait_until
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise


POOL_START_SECONDS = 180.0  # as long as `WarmPool.start` itself waits: under load (16 test files at once) two workers took over 60 s to start (2026-11-02)


def _pump(until, seconds: float = 60.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        _APP.processEvents()
        if until():
            return True
        time.sleep(0.01)
    _APP.processEvents()
    return until()


class PerformanceModeTaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = _Dataset()
        cls.previous_runtime = set_runtime(PerfRuntime(PerfPreferences(mode="manual", manual_workers=2)))

    @classmethod
    def tearDownClass(cls) -> None:
        set_runtime(cls.previous_runtime)
        cls.data.close()

    def setUp(self) -> None:
        self.task = ScanTask()
        self.states: list[tuple[str, int]] = []
        self.finished: list[tuple] = []
        self.completed: list = []
        self.task.pool_state_changed.connect(lambda state, workers: self.states.append((state, workers)))
        self.task.task_finished.connect(lambda *args: self.finished.append(args))
        self.task.completed.connect(self.completed.append)
        self.addCleanup(self.task.shutdown)

    def _run(self, **kwargs) -> None:
        self.finished.clear()
        self.completed.clear()
        self.task.start(self.data.source(), **{"processes": 2, **kwargs})
        self.assertTrue(_pump(lambda: bool(self.finished)))

    def test_performance_mode_starts_the_workers_on_its_own_thread_and_a_scan_uses_them(self) -> None:
        self.assertEqual(self.task.mode(), MODE_NORMAL)
        self.task.set_mode(MODE_PERFORMANCE)
        self.assertTrue(_pump(lambda: ("ready", 2) in self.states), f"states: {self.states}")
        self.assertEqual([s for s, _ in self.states][:2], ["starting", "ready"])
        warm = self.task._warm
        pids = warm.worker_pids()
        self._run()
        self.assertEqual(self.finished[0][1], "completed")
        self.assertTrue(self.completed[0].warm_pool)
        self.assertGreater(self.completed[0].first_cube_seconds, 0.0)
        self.assertIn("performance mode", self.finished[0][2])
        # The scan ran on the processes that were already there: no new pid. (A subset, not equal: `worker_pids` asks each worker with a short ping, and
        # under load one worker can answer two pings, so a pid can be missing from one answer; seen 2026-11-03 with 16 test files at once.)
        self.assertLessEqual(warm.worker_pids(), pids)
        self.task.set_mode(MODE_NORMAL)
        self.assertEqual(self.states[-1], ("off", 0))
        self.assertTrue(_wait_until(lambda: _gone(pids), 30))
        self._run(processes=1)
        self.assertFalse(self.completed[0].warm_pool)

    def test_a_mode_chosen_during_a_scan_is_applied_when_it_has_ended(self) -> None:
        self.task.start(self.data.source(), processes=1)  # in this process: the test is about the mode, not the workers
        self.task.set_mode(MODE_PERFORMANCE, start_pool=False)  # while the scan runs
        self.assertEqual(self.task.mode(), MODE_NORMAL)
        self.assertTrue(_pump(lambda: bool(self.finished)))
        self.assertTrue(_pump(lambda: self.task.mode() == MODE_PERFORMANCE))
        self.assertFalse(self.completed[0].warm_pool)  # that scan started its own workers

    def test_a_remembered_mode_waits_for_start_pool_and_start_pool_is_idempotent(self) -> None:
        self.task.set_mode(MODE_PERFORMANCE, start_pool=False)
        _pump(lambda: bool(self.states), 0.5)
        self.assertEqual(self.states, [])
        self.assertFalse(self.task._warm.is_ready())
        self.task.start_pool()
        self.task.start_pool()  # a second call while the first is going does nothing
        self.assertTrue(_pump(lambda: ("ready", 2) in self.states, POOL_START_SECONDS))
        self.task.start_pool()  # already running: nothing
        _pump(lambda: False, 0.3)
        self.assertEqual([s for s, _ in self.states].count("starting"), 1)

    def test_a_pool_that_cannot_start_is_reported_and_scans_still_run(self) -> None:
        with mock.patch.object(WarmPool, "start", side_effect=RuntimeError("no processes")):
            self.task.set_mode(MODE_PERFORMANCE)
            self.assertTrue(_pump(lambda: any(s == "failed" for s, _ in self.states)))
        self._run()
        self.assertEqual(self.finished[0][1], "completed")

    def test_idle_workers_are_closed_and_start_again_when_something_is_out_of_date_or_with_a_scan(self) -> None:
        # 2026-12-04: Performance is the app's only mode, so an app left open must not hold the workers' memory for hours.
        self.task.set_mode(MODE_PERFORMANCE)
        self.assertTrue(_pump(lambda: ("ready", 2) in self.states, POOL_START_SECONDS))
        pids = self.task._warm.worker_pids()
        self.task.wake_pool()  # not closed: nothing to do
        self.task._close_if_idle()  # the pool started just now: it stays
        self.assertTrue(self.task._warm.is_ready())
        self.task._last_used -= scan_task.IDLE_CLOSE_SECONDS + 1
        self.task._close_if_idle()
        self.assertEqual(self.states[-1], ("idle", 0))
        self.assertTrue(_pump(lambda: not self.task._warm.is_ready(), 30))
        self.assertTrue(_wait_until(lambda: _gone(pids), 30))
        self.states.clear()
        self.task.wake_pool()  # something became out of date
        self.assertTrue(_pump(lambda: ("ready", 2) in self.states, POOL_START_SECONDS))
        # Closed again, then a scan without a wake-up: the scan starts the workers itself and the pool is ready afterwards.
        self.task._last_used -= scan_task.IDLE_CLOSE_SECONDS + 1
        self.task._close_if_idle()
        self.assertTrue(_pump(lambda: not self.task._warm.is_ready(), 30))
        self.states.clear()
        self._run()
        self.assertEqual(self.finished[0][1], "completed")
        self.assertTrue(self.completed[0].warm_pool)
        self.assertTrue(_pump(lambda: ("ready", 2) in self.states, 10))

    def test_shutdown_closes_the_pool_at_quit(self) -> None:
        self.task.set_mode(MODE_PERFORMANCE)
        self.assertTrue(_pump(lambda: ("ready", 2) in self.states, POOL_START_SECONDS))
        pids = self.task._warm.worker_pids()
        self.task.shutdown()
        self.assertTrue(_wait_until(lambda: _gone(pids), 30))

    def test_quit_ends_the_workers_without_waiting_for_them(self) -> None:
        self.task.set_mode(MODE_PERFORMANCE)
        self.assertTrue(_pump(lambda: ("ready", 2) in self.states, POOL_START_SECONDS))
        warm = self.task._warm
        with mock.patch.object(warm, "shutdown", wraps=warm.shutdown) as shutdown:
            self.task.shutdown()
        shutdown.assert_called_once_with(kill=True)

    def test_the_numbers_of_a_performance_mode_scan_equal_a_normal_one(self) -> None:
        plan = self.data.plan()
        normal = sorted(scan_cubes(plan.jobs, plan.settings, processes=1), key=lambda r: r.cube_pos)
        self.task.set_mode(MODE_PERFORMANCE)
        self.assertTrue(_pump(lambda: ("ready", 2) in self.states, POOL_START_SECONDS))
        arrays = {}
        task = ScanTask(on_result=lambda p, a, s: arrays.setdefault("a", a))
        self.addCleanup(task.shutdown)
        task._warm, task._mode = self.task._warm, MODE_PERFORMANCE  # the same ready pool
        done = []
        task.task_finished.connect(lambda *args: done.append(args))
        task.start(self.data.source(), processes=2)
        self.assertTrue(_pump(lambda: bool(done), POOL_START_SECONDS))
        self.assertEqual(done[0][1], "completed")
        for cube_pos, result in enumerate(normal):
            self.assertTrue(np.array_equal(arrays["a"].values["mean"][cube_pos][:, [0, 1], :], result.values["mean"], equal_nan=True))


if __name__ == "__main__":
    unittest.main()
