"""`gc_freeze.LongLivedObjects` and `analysis.gil_yield.let_gui_run` (2026-12-01, `docs/perf_resource_sanity_pass_2026-12-01.md`)."""

from __future__ import annotations

import gc
import sys
import threading
import unittest
from unittest import mock

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()
APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app import gc_freeze
    from lspr_imaging_app.analysis import gil_yield
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise


class LongLivedObjectsTest(unittest.TestCase):
    def tearDown(self) -> None:
        gc.unfreeze()  # never leave a test process frozen

    def test_off_until_switched_on(self) -> None:
        objects = gc_freeze.LongLivedObjects()
        self.assertFalse(objects.active)
        objects.on_task_done("session_load", "completed")
        self.assertEqual(gc.get_freeze_count(), 0)

    def test_a_finished_load_freezes_and_a_new_dataset_thaws(self) -> None:
        objects = gc_freeze.LongLivedObjects()
        objects.switch_on(environ={})
        objects.on_task_done("session_load", "completed")
        self.assertGreater(gc.get_freeze_count(), 0)
        objects.thaw("dataset_loaded")
        self.assertEqual(gc.get_freeze_count(), 0)

    def test_other_tasks_and_failed_loads_do_not_freeze(self) -> None:
        objects = gc_freeze.LongLivedObjects()
        objects.switch_on(environ={})
        objects.on_task_done("sensorgram.compute", "completed")
        objects.on_task_done("session_load", "failed")
        objects.on_task_done("app.startup", "cancelled")
        self.assertEqual(gc.get_freeze_count(), 0)

    def test_the_environment_switch_keeps_it_off(self) -> None:
        objects = gc_freeze.LongLivedObjects()
        objects.switch_on(environ={gc_freeze.ENV_VAR: "0"})
        self.assertFalse(objects.active)


class LetGuiRunTest(unittest.TestCase):
    def test_the_main_thread_never_sleeps(self) -> None:
        with mock.patch.object(gil_yield.time, "sleep") as sleep:
            for _ in range(5):
                gil_yield.let_gui_run()
        sleep.assert_not_called()

    def test_a_background_thread_sleeps_after_each_interval_of_work(self) -> None:
        clock = [100.0]
        sleeps: list[float] = []

        def work() -> None:
            for _ in range(10):
                gil_yield.let_gui_run()
                clock[0] += gil_yield.INTERVAL_S / 2  # two calls per interval of work

        with mock.patch.object(gil_yield.time, "perf_counter", side_effect=lambda: clock[0]), mock.patch.object(gil_yield.time, "sleep", side_effect=sleeps.append):
            thread = threading.Thread(target=work)
            thread.start()
            thread.join()
        self.assertEqual(len(sleeps), 4)  # calls at 0, .5, 1 (sleep), 1.5, 2 (sleep), ... of the interval: one sleep per interval after the first
        self.assertTrue(all(s == gil_yield.SLEEP_S for s in sleeps))


if __name__ == "__main__":
    unittest.main()
