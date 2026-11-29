"""`tools/run_progress.py` (progress file, ETA, pause / stop) and its use by `tools/run_tests_per_file.py`: pure logic, no Qt.

The ETA is arithmetic on remembered file times, so it is pinned with small numbers worked out by hand. Pause / Stop are tested with real child processes.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

from tests._paths import REPO_ROOT

TOOLS = REPO_ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
import run_progress as rp  # noqa: E402

_SPEC = importlib.util.spec_from_file_location("run_tests_per_file", TOOLS / "run_tests_per_file.py")
runner = importlib.util.module_from_spec(_SPEC)
sys.modules["run_tests_per_file"] = runner
_SPEC.loader.exec_module(runner)


class EstimateTests(unittest.TestCase):
    def test_nothing_left_is_zero(self) -> None:
        self.assertEqual(rp.estimate_remaining({"a": 10.0}, {"a": 10.0}, {}, [], 4).eta_s, 0.0)

    def test_remembered_times_divided_by_files_at_a_time(self) -> None:
        expected = {"a": 10.0, "b": 10.0, "c": 10.0, "d": 10.0}
        estimate = rp.estimate_remaining(expected, {}, {}, ["a", "b", "c", "d"], 2)
        self.assertAlmostEqual(estimate.eta_s, 20.0)  # 40 s of work on 2 lanes
        self.assertEqual(estimate.basis, "past timings")

    def test_the_longest_single_file_is_a_floor(self) -> None:
        estimate = rp.estimate_remaining({"big": 100.0, "s1": 1.0, "s2": 1.0}, {}, {}, ["big", "s1", "s2"], 4)
        self.assertAlmostEqual(estimate.eta_s, 100.0)  # 102 s / 4 would be 25 s, but one file cannot be split

    def test_running_file_counts_only_what_is_left_of_it(self) -> None:
        estimate = rp.estimate_remaining({"a": 60.0}, {}, {"a": 45.0}, [], 1)
        self.assertAlmostEqual(estimate.eta_s, 15.0)

    def test_running_file_over_its_time_assumes_a_quarter_left(self) -> None:
        estimate = rp.estimate_remaining({"a": 40.0}, {}, {"a": 90.0}, [], 1)
        self.assertAlmostEqual(estimate.eta_s, 10.0)

    def test_a_slow_run_scales_the_estimate(self) -> None:
        expected = {n: 10.0 for n in "abcdefgh"}
        finished = {"a": 20.0, "b": 20.0, "c": 20.0}  # twice as slow as remembered
        estimate = rp.estimate_remaining(expected, finished, {}, ["d", "e", "f", "g", "h"], 1)
        self.assertAlmostEqual(estimate.factor, 2.0)
        self.assertAlmostEqual(estimate.eta_s, 100.0)

    def test_too_few_finished_files_do_not_move_the_factor(self) -> None:
        estimate = rp.estimate_remaining({"a": 10.0, "b": 10.0, "c": 10.0}, {"a": 40.0}, {}, ["b", "c"], 1)
        self.assertEqual(estimate.factor, 1.0)

    def test_the_factor_is_limited(self) -> None:
        expected = {n: 1.0 for n in "abcdef"}
        estimate = rp.estimate_remaining(expected, {"a": 100.0, "b": 100.0, "c": 100.0}, {}, ["d", "e", "f"], 1)
        self.assertEqual(estimate.factor, rp.SPEED_FACTOR_LIMITS[1])

    def test_without_history_the_average_so_far_is_used(self) -> None:
        estimate = rp.estimate_remaining({}, {"a": 10.0, "b": 30.0}, {}, ["c", "d"], 1)
        self.assertEqual(estimate.basis, "average so far")
        self.assertAlmostEqual(estimate.eta_s, 40.0)

    def test_without_any_data_a_fallback_is_used_and_said(self) -> None:
        estimate = rp.estimate_remaining({}, {}, {}, ["a"], 1)
        self.assertEqual(estimate.basis, "no data")
        self.assertAlmostEqual(estimate.eta_s, rp.FALLBACK_SECONDS)

    def test_a_file_without_history_counts_as_the_average_of_the_known_ones(self) -> None:
        estimate = rp.estimate_remaining({"a": 10.0, "b": 30.0}, {}, {}, ["a", "new"], 1)
        self.assertAlmostEqual(estimate.eta_s, 30.0)  # 10 + the average 20


class FormatTests(unittest.TestCase):
    def test_durations(self) -> None:
        self.assertEqual(rp.format_duration(0), "0:00")
        self.assertEqual(rp.format_duration(75), "1:15")
        self.assertEqual(rp.format_duration(3725), "1:02:05")
        self.assertEqual(rp.format_duration(None), "-")
        self.assertEqual(rp.format_duration(-5), "0:00")


class HistoryTests(unittest.TestCase):
    def test_blend_and_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "h.json"
            self.assertEqual(rp.load_history(path), {})
            rp.update_history({"a": 10.0}, path)
            rp.update_history({"a": 20.0, "b": 5.0}, path)
            history = rp.load_history(path)
            self.assertAlmostEqual(history["a"], 15.0)  # half old, half new
            self.assertAlmostEqual(history["b"], 5.0)

    def test_a_broken_file_is_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "h.json"
            path.write_text("{not json", encoding="utf-8")
            self.assertEqual(rp.load_history(path), {})


class WriterAndSummaryTests(unittest.TestCase):
    def setUp(self) -> None:
        self._folder = tempfile.TemporaryDirectory()
        self.addCleanup(self._folder.cleanup)
        self.path = Path(self._folder.name) / "progress.json"

    def test_a_whole_run_as_the_window_sees_it(self) -> None:
        files = ["tests/a.py", "tests/b.py", "tests/c.py"]
        writer = rp.ProgressWriter(self.path, files, 2, "test_*.py", {"tests/a.py": 10.0, "tests/b.py": 10.0, "tests/c.py": 10.0})
        writer.file_started("tests/a.py")
        writer.file_started("tests/b.py")
        summary = rp.summarize(rp.read_json(self.path), time.time(), runner_alive=True)
        self.assertEqual((summary.state, summary.done, summary.total, len(summary.running)), ("running", 0, 3, 2))
        self.assertIsNotNone(summary.eta)
        writer.file_finished("tests/a.py", "ok", 9.0, 12, 1)
        writer.file_finished("tests/b.py", "FAIL", 3.0, 4, 0, "line1\nline2\nBoom")
        writer.file_started("tests/c.py")
        writer.file_finished("tests/c.py", "ok", 2.0, 3, 0)
        writer.finish("finished")
        data = rp.read_json(self.path)
        summary = rp.summarize(data, time.time(), runner_alive=False)
        self.assertEqual((summary.state, summary.done, summary.tests, summary.skipped, summary.failed), ("finished", 3, 19, 1, 1))
        self.assertIsNone(summary.eta)
        self.assertIn("Boom", data["finished"]["tests/b.py"]["output"])
        self.assertNotIn("output", data["finished"]["tests/a.py"])  # a passing file keeps no output: the file stays small

    def test_a_retry_replaces_the_failed_entry_and_is_counted_as_passed_alone(self) -> None:
        writer = rp.ProgressWriter(self.path, ["tests/a.py"], 1, "x", {})
        writer.file_started("tests/a.py")
        writer.file_finished("tests/a.py", "TIMEOUT", 600.0, 0, 0, "no result after 600 s")
        writer.set_phase("retry")
        writer.file_started("tests/a.py")
        writer.file_finished("tests/a.py", "ok", 40.0, 17, 0, "no result after 600 s", first_status="TIMEOUT")
        writer.finish("finished")
        summary = rp.summarize(rp.read_json(self.path), time.time(), False)
        self.assertEqual((summary.done, summary.failed, summary.passed_alone), (1, 0, 1))
        self.assertIn("no result", rp.read_json(self.path)["finished"]["tests/a.py"]["output"])  # what went wrong the first time stays readable

    def test_only_the_last_lines_of_an_output_are_kept(self) -> None:
        writer = rp.ProgressWriter(self.path, ["tests/a.py"], 1, "x", {})
        writer.file_finished("tests/a.py", "FAIL", 1.0, 1, 0, "\n".join(f"line {i}" for i in range(500)))
        lines = rp.read_json(self.path)["finished"]["tests/a.py"]["output"].splitlines()
        self.assertEqual(len(lines), rp.OUTPUT_LINES_KEPT)
        self.assertEqual(lines[-1], "line 499")

    def test_a_dead_runner_is_noticed(self) -> None:
        writer = rp.ProgressWriter(self.path, ["tests/a.py"], 1, "x", {})
        writer.file_started("tests/a.py")
        data = rp.read_json(self.path)
        self.assertEqual(rp.summarize(data, time.time(), runner_alive=False).state, "lost")
        self.assertEqual(rp.summarize(data, time.time() + rp.STALE_AFTER_S + 1, runner_alive=None).state, "lost")  # no heartbeat and no way to ask
        self.assertEqual(rp.summarize(data, time.time() + rp.STALE_AFTER_S + 1, runner_alive=True).state, "running")  # a long file: alive, so not lost

    def test_stopped_files_are_not_failures(self) -> None:
        writer = rp.ProgressWriter(self.path, ["tests/a.py", "tests/b.py"], 1, "x", {})
        writer.file_finished("tests/a.py", "ok", 1.0, 5, 0)
        writer.file_finished("tests/b.py", "STOPPED", 1.0, 0, 0)
        writer.finish("stopped")
        summary = rp.summarize(rp.read_json(self.path), time.time(), False)
        self.assertEqual((summary.state, summary.done, summary.failed), ("stopped", 1, 0))

    def test_no_file_yet(self) -> None:
        self.assertEqual(rp.summarize(None, time.time()).state, "idle")


class ControlTests(unittest.TestCase):
    def setUp(self) -> None:
        self._folder = tempfile.TemporaryDirectory()
        self.addCleanup(self._folder.cleanup)
        self.path = Path(self._folder.name) / "control.txt"

    def test_an_old_command_is_forgotten_at_the_start_of_a_run(self) -> None:
        self.path.write_text("stop", encoding="utf-8")
        control = rp.RunControl(self.path)
        control.poll()
        self.assertFalse(control.stopped)

    def test_pause_and_resume(self) -> None:
        control = rp.RunControl(self.path)
        rp.send_command("pause", self.path)
        control.poll()
        self.assertTrue(control.paused)
        rp.send_command("run", self.path)
        control.poll()
        self.assertFalse(control.paused)

    def test_wait_if_paused_blocks_until_resume(self) -> None:
        control = rp.RunControl(self.path)
        control.paused = True
        released = threading.Event()

        def wait() -> None:
            control.wait_if_paused()
            released.set()

        thread = threading.Thread(target=wait, daemon=True)
        thread.start()
        self.assertFalse(released.wait(0.5))  # still paused
        control.paused = False
        self.assertTrue(released.wait(2.0))

    def test_stop_kills_running_processes_and_their_children(self) -> None:
        control = rp.RunControl(self.path)
        parent = subprocess.Popen([sys.executable, "-c", "import subprocess,sys,time; subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); time.sleep(60)"])
        self.addCleanup(lambda: parent.poll() is None and parent.kill())
        control.register(parent)
        time.sleep(0.5)
        rp.send_command("stop", self.path)
        control.poll()
        self.assertTrue(control.stopped)
        self.assertIsNotNone(parent.wait(timeout=10))

    def test_a_stopped_run_starts_no_new_file(self) -> None:
        control = rp.RunControl(self.path)
        control.stopped = True
        result = runner.run_controlled(next((REPO_ROOT / "tests").rglob("test_run_tests_per_file.py")), 60, control, None)
        self.assertEqual(result.status, "NOT RUN")


class RunnerIntegrationTests(unittest.TestCase):
    def test_a_real_one_file_run_reports_progress_and_remembers_the_time(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            progress, history = Path(folder) / "progress.json", Path(folder) / "history.json"
            code = runner.main(["--pattern", "test_run_tests_per_file.py", "--progress-file", str(progress), "--history-file", str(history), "--quiet"])
            self.assertEqual(code, 0)
            data = json.loads(progress.read_text(encoding="utf-8"))
            self.assertEqual((data["state"], data["total"]), ("finished", 1))
            entry = data["finished"]["tests/unit/test_run_tests_per_file.py"]
            self.assertEqual(entry["status"], "ok")
            self.assertGreater(entry["tests"], 0)
            self.assertIn("tests/unit/test_run_tests_per_file.py", rp.load_history(history))
            self.assertFalse((Path(folder) / "monitor.pid").exists())  # without --gui no window is opened

    def test_without_progress_file_nothing_is_written(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            history = Path(folder) / "history.json"
            runner.main(["--pattern", "test_run_tests_per_file.py", "--history-file", str(history), "--quiet"])
            self.assertFalse(history.exists())  # normal and CI runs leave no trace


if __name__ == "__main__":
    unittest.main()
