"""The start-up ping of a warm pool waits for every worker (`analysis/scan._ping_process`, 2026-12-02).

Why: a ping that only paused 0.3 s let the first worker take the second ping when the second worker was slow to start (a busy machine), so a
2-worker pool reported one pid ("1 != 2": 6 of 8 starts with 12 busy processes on 8 cores). With the barrier each ping keeps its worker until
every worker has one. These tests call the function from threads (the barrier is a module global that a worker's `_init_process` sets); the
real pool is covered by `tests/integration/test_lspri_analysis_warm_pool.py`.
"""

from __future__ import annotations

import os
import sys
import threading
import unittest

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()
APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.analysis import scan
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise


class PingBarrierTests(unittest.TestCase):
    def setUp(self) -> None:
        self.addCleanup(setattr, scan, "_START_BARRIER", scan._START_BARRIER)

    def _ping_in_thread(self) -> tuple[threading.Thread, threading.Event]:
        done = threading.Event()
        thread = threading.Thread(target=lambda: (scan._ping_process(0.0), done.set()), daemon=True)
        thread.start()
        return thread, done

    def test_a_ping_waits_until_every_worker_has_taken_one(self) -> None:
        scan._START_BARRIER = threading.Barrier(2)
        first, first_done = self._ping_in_thread()
        self.assertFalse(first_done.wait(0.3), "the first ping returned before the second worker had a ping")
        second, second_done = self._ping_in_thread()
        self.assertTrue(first_done.wait(5.0) and second_done.wait(5.0))
        first.join(5.0)
        second.join(5.0)

    def test_the_barrier_can_be_used_again_by_the_next_batch(self) -> None:
        scan._START_BARRIER = threading.Barrier(2)
        for _ in range(2):
            pairs = [self._ping_in_thread() for _ in range(2)]
            self.assertTrue(all(done.wait(5.0) for _thread, done in pairs))

    def test_a_broken_barrier_falls_back_to_the_pause_and_still_answers(self) -> None:
        barrier = threading.Barrier(2)
        barrier.abort()
        scan._START_BARRIER = barrier
        self.assertEqual(scan._ping_process(0.0), os.getpid())

    def test_without_a_barrier_a_ping_answers_at_once(self) -> None:
        scan._START_BARRIER = None
        self.assertEqual(scan._ping_process(0.0), os.getpid())

    def test_init_process_sets_the_barrier_and_the_check_process_call_leaves_it_off(self) -> None:
        barrier = threading.Barrier(2)
        scan._init_process(False, None, 1.0, barrier)
        self.assertIs(scan._START_BARRIER, barrier)
        scan._init_process(False, None, 1.0)  # the call `scan_check_process.py` makes: three positional arguments
        self.assertIsNone(scan._START_BARRIER)


if __name__ == "__main__":
    unittest.main()
