"""`threaded_task.ThreadedTask` and `newest_request.NewestRequestRunner`: the shared background-task rules, on real threads.

ThreadedTask: exactly one `task_finished` per run; Cancel; expected errors vs crashes; a stale run (`invalidate` / `abandon`) is
dropped; a run replaced by a new one (`_supersede_run`) ends at once and its late result is ignored; a held result
(`_may_install_now`) keeps the run going until `_retry_held` installs it or Cancel / `abandon` drops it.
NewestRequestRunner: only the newest waiting request runs next; error texts.
"""

from __future__ import annotations

import sys
import threading
import time
import unittest

from PyQt6 import QtWidgets

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.newest_request import NewestRequestRunner
    from lspr_imaging_app.progress import Cancelled
    from lspr_imaging_app.threaded_task import TaskRefused, ThreadedTask
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

_APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _pump_until(condition, seconds: float = 10.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        _APP.processEvents()
        if condition():
            return True
        time.sleep(0.005)
    return condition()


class _Expected(Exception):
    pass


class _Task(ThreadedTask):
    """`start(job)`: runs ``job(cancelled)`` on the thread; ``replace=True`` supersedes a running run."""

    task_id = "test"
    task_label = "Test"
    expected_errors = (_Expected,)

    def __init__(self) -> None:
        super().__init__()
        self.installed: list[object] = []
        self.finished: list[tuple[str, str]] = []
        self.allow_install = True
        self.task_finished.connect(lambda _id, outcome, message: self.finished.append((outcome, message)))

    def start(self, job, *, replace: bool = False) -> None:
        if replace:
            self._supersede_run()
        self._begin_run()
        cancelled = self._cancel_event.is_set
        self._start_thread(lambda: job(cancelled))

    def _may_install_now(self) -> bool:
        return self.allow_install

    def _on_result(self, result: object) -> tuple[str, object]:
        if result == "refuse":
            raise TaskRefused("refused")
        self.installed.append(result)
        return f"got {result}", result


def _wait_for_cancel(cancelled) -> str:
    while not cancelled():
        time.sleep(0.002)
    raise Cancelled()


class TestThreadedTask(unittest.TestCase):
    def setUp(self) -> None:
        self.task = _Task()

    def _wait_idle(self) -> None:
        self.assertTrue(_pump_until(lambda: not self.task.is_running()))
        _APP.processEvents()

    def test_success_installs_and_reports_once(self) -> None:
        self.task.start(lambda _c: 7)
        self._wait_idle()
        self.assertEqual(self.task.installed, [7])
        self.assertEqual(self.task.finished, [("completed", "got 7")])

    def test_cancel_reports_cancelled(self) -> None:
        self.task.start(_wait_for_cancel)
        self.task.cancel()
        self._wait_idle()
        self.assertEqual(self.task.finished, [("cancelled", "")])

    def test_expected_error_fails_with_its_own_text_and_crash_has_a_generic_one(self) -> None:
        def expected(_c):
            raise _Expected("no array found")

        def crash(_c):
            raise RuntimeError("boom")

        self.task.start(expected)
        self._wait_idle()
        with self.assertLogs(level="ERROR"):
            self.task.start(crash)
            self._wait_idle()
        self.assertEqual(self.task.finished, [("failed", "no array found"), ("failed", "Unexpected error: boom")])

    def test_refused_result_is_a_failure(self) -> None:
        self.task.start(lambda _c: "refuse")
        self._wait_idle()
        self.assertEqual(self.task.finished, [("failed", "refused")])
        self.assertEqual(self.task.installed, [])

    def test_invalidated_run_is_dropped_even_when_it_finishes(self) -> None:
        gate = threading.Event()
        self.task.start(lambda _c: (gate.wait(5), 1)[1])  # ignores cancel: finishes with a result
        self.task.invalidate()
        gate.set()
        self._wait_idle()
        self.assertEqual(self.task.installed, [])
        self.assertEqual(self.task.finished, [("cancelled", ThreadedTask.stopped_message)])

    def test_abandoned_run_ends_as_failed_with_the_reason(self) -> None:
        self.task.start(_wait_for_cancel)
        self.task.abandon("the image was rotated")
        self._wait_idle()
        self.assertEqual(self.task.finished, [("failed", "the image was rotated")])

    def test_abandon_does_nothing_when_idle(self) -> None:
        self.task.abandon("why")
        self.task.start(lambda _c: 1)
        self._wait_idle()
        self.assertEqual(self.task.finished, [("completed", "got 1")])

    def test_superseded_run_ends_at_once_and_its_late_result_is_ignored(self) -> None:
        gate = threading.Event()
        running: list[bool] = []
        self.task.running_changed.connect(running.append)
        self.task.start(lambda _c: (gate.wait(0.5), "old")[1])  # ignores cancel for a while, then returns a result
        self.task.start(lambda _c: (gate.wait(5), "new")[1], replace=True)
        self.assertEqual(self.task.finished, [("cancelled", "")], "the replaced run is reported at once")
        self.assertTrue(self.task.is_running(), "the new run goes on")
        time.sleep(0.6)  # the old thread ends and its result arrives
        _APP.processEvents()
        self.assertTrue(self.task.is_running(), "the old run's late result must not end the new one")
        gate.set()
        self._wait_idle()
        self.assertEqual(self.task.installed, ["new"])
        self.assertEqual(self.task.finished, [("cancelled", ""), ("completed", "got new")])
        self.assertEqual(running, [True, False, True, False])

    def test_cancel_flag_is_fresh_for_each_run(self) -> None:
        self.task.start(_wait_for_cancel)
        self.task.cancel()
        self._wait_idle()
        self.task.start(lambda cancelled: cancelled())
        self._wait_idle()
        self.assertEqual(self.task.installed, [False])

    def test_held_result_waits_and_is_installed_on_retry(self) -> None:
        self.task.allow_install = False
        self.task.start(lambda _c: 5)
        self.assertTrue(_pump_until(lambda: self.task._is_holding()))
        self.assertTrue(self.task.is_running())
        self.assertEqual(self.task.finished, [])
        self.task._retry_held()  # still not allowed
        self.assertTrue(self.task.is_running())
        self.task.allow_install = True
        self.task._retry_held()
        self.assertFalse(self.task.is_running())
        self.assertEqual(self.task.installed, [5])
        self.assertEqual(self.task.finished, [("completed", "got 5")])

    def test_held_result_is_dropped_by_cancel_and_by_abandon(self) -> None:
        self.task.allow_install = False
        self.task.start(lambda _c: 5)
        self.assertTrue(_pump_until(lambda: self.task._is_holding()))
        self.task.cancel()
        self.task.start(lambda _c: 6)
        self.assertTrue(_pump_until(lambda: self.task._is_holding()))
        self.task.abandon("cropped")
        self.assertFalse(self.task.is_running())
        self.assertEqual(self.task.installed, [])
        self.assertEqual(self.task.finished, [("cancelled", ""), ("failed", "cropped")])


class TestNewestRequestRunner(unittest.TestCase):
    def test_only_the_newest_waiting_request_runs_next(self) -> None:
        runner = NewestRequestRunner("test-runner", "crashed", (_Expected,))
        answers: list[tuple[int, object, str]] = []
        runner.done.connect(lambda serial, result, error: answers.append((serial, result, error)))
        gate = threading.Event()
        runner.request(1, lambda: (gate.wait(5), "one")[1])
        runner.request(2, lambda: "two")
        runner.request(3, lambda: "three")
        self.assertTrue(runner.is_busy())
        gate.set()
        self.assertTrue(_pump_until(lambda: len(answers) == 2 and not runner.is_busy()))
        self.assertEqual(answers, [(1, "one", ""), (3, "three", "")])

    def test_error_texts(self) -> None:
        runner = NewestRequestRunner("test-runner", "crashed", (_Expected,))
        answers: list[tuple[int, object, str]] = []
        runner.done.connect(lambda serial, result, error: answers.append((serial, result, error)))

        def expected():
            raise _Expected("too few peaks")

        def crash():
            raise RuntimeError("boom")

        runner.request(1, expected)
        self.assertTrue(_pump_until(lambda: len(answers) == 1))
        with self.assertLogs("lspr_imaging_app.newest_request", level="ERROR"):
            runner.request(2, crash)
            self.assertTrue(_pump_until(lambda: len(answers) == 2))
        self.assertEqual(answers, [(1, None, "too few peaks"), (2, None, "Unexpected error: boom")])

    def test_dropped_pending_request_does_not_run(self) -> None:
        runner = NewestRequestRunner("test-runner", "crashed")
        answers: list[int] = []
        runner.done.connect(lambda serial, _r, _e: answers.append(serial))
        gate = threading.Event()
        runner.request(1, lambda: gate.wait(5))
        runner.request(2, lambda: None)
        runner.drop_pending()
        gate.set()
        self.assertTrue(_pump_until(lambda: not runner.is_busy()))
        _APP.processEvents()
        self.assertEqual(answers, [1])


if __name__ == "__main__":
    unittest.main()
