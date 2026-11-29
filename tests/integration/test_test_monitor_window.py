"""`tools/test_monitor.py`: the window shows what `run_progress.summarize` works out, and its buttons write the right word to `control.txt`.

Offscreen (the tests' default platform, nothing is drawn on a screen), never `.exec()`; the window is fed a progress file by hand and its timer is stopped, so each
step calls `_tick()` itself. Nothing is started: no test run, no child process.
"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import time
import unittest
from pathlib import Path

from tests._paths import REPO_ROOT, ensure_repo_paths

ensure_repo_paths()

TOOLS = REPO_ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
import run_progress as rp  # noqa: E402

try:
    from PyQt6.QtWidgets import QApplication
except ImportError as exc:  # pragma: no cover
    raise unittest.SkipTest(f"PyQt6 is not installed: {exc}")

_SPEC = importlib.util.spec_from_file_location("lspr_test_monitor_tool", TOOLS / "test_monitor.py")
monitor = importlib.util.module_from_spec(_SPEC)
sys.modules["lspr_test_monitor_tool"] = monitor
_SPEC.loader.exec_module(monitor)

FILES = [f"tests/unit/test_{n}.py" for n in "abcd"]


class MonitorWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self._folder = tempfile.TemporaryDirectory()
        self.addCleanup(self._folder.cleanup)
        self.progress = Path(self._folder.name) / "progress.json"
        self.control = Path(self._folder.name) / "control.txt"
        self.window = monitor.MonitorWindow(self.progress)
        self.window._timer.stop()
        self.addCleanup(self.window.deleteLater)

    def _tick(self) -> None:
        self.window._progress_stamp = None  # the file was rewritten within the same clock tick as the last read: read it again
        self.window._tick()

    def test_no_run_yet_offers_only_start(self) -> None:
        self.assertEqual(self.window.state_label.text(), "No run yet")
        self.assertTrue(self.window.start_button.isEnabled())
        self.assertFalse(self.window.pause_button.isEnabled())
        self.assertFalse(self.window.stop_button.isEnabled())

    def test_a_run_in_progress(self) -> None:
        writer = rp.ProgressWriter(self.progress, FILES, 2, "test_*.py", {name: 10.0 for name in FILES})
        writer.file_started(FILES[0])
        writer.file_started(FILES[1])
        writer.file_finished(FILES[0], "ok", 9.0, 12, 0)
        writer.file_finished(FILES[1], "FAIL", 3.0, 4, 0, "Traceback...\nBoom")
        self._tick()
        window = self.window
        self.assertEqual(window.state_label.text(), "Running")
        self.assertEqual((window.bar.value(), window.bar.maximum()), (2, 4))
        self.assertIn("16 tests", window.stats_label.text())
        self.assertIn("1 not passing", window.stats_label.text())
        self.assertIn("ETA", window.stats_label.text())
        self.assertEqual(window.table.rowCount(), 2)
        self.assertFalse(window.start_button.isEnabled())
        self.assertTrue(window.pause_button.isEnabled() and window.stop_button.isEnabled())
        failed_row = next(r for r in range(2) if window.table.item(r, 0).text() == "FAIL")
        window.table.selectRow(failed_row)
        self.assertIn("Boom", window.output.toPlainText())

    def test_buttons_write_commands(self) -> None:
        rp.ProgressWriter(self.progress, FILES, 2, "x", {})  # a running run
        self._tick()
        self.window._control_file = self.control
        self.window.pause_button.click()
        self.assertEqual(self.control.read_text(encoding="utf-8"), "pause")
        writer_state = rp.read_json(self.progress)
        writer_state["state"] = "paused"
        rp.write_json_atomically(self.progress, writer_state)
        self._tick()
        self.assertEqual(self.window.pause_button.text(), "Resume")
        self.window.pause_button.click()
        self.assertEqual(self.control.read_text(encoding="utf-8"), "run")
        self.window.stop_button.click()
        self.assertEqual(self.control.read_text(encoding="utf-8"), "stop")

    def test_a_finished_run_can_be_started_again(self) -> None:
        writer = rp.ProgressWriter(self.progress, FILES[:1], 1, "x", {})
        writer.file_started(FILES[0])
        writer.file_finished(FILES[0], "ok", 1.0, 3, 0)
        writer.finish("finished")
        self._tick()
        self.assertEqual(self.window.state_label.text(), "Finished")
        self.assertTrue(self.window.start_button.isEnabled())
        self.assertFalse(self.window.stop_button.isEnabled())

    def test_a_dead_runner_is_shown_as_such(self) -> None:
        writer = rp.ProgressWriter(self.progress, FILES, 2, "x", {}, pid=2**22 + 12345)  # no such process
        writer.file_started(FILES[0])
        self._tick()
        self.assertIn("stopped without finishing", self.window.state_label.text())
        self.assertTrue(self.window.start_button.isEnabled())

    def test_start_with_a_pattern_that_matches_nothing_says_so_and_starts_nothing(self) -> None:
        self.window.pattern.setText("test_no_such_file_anywhere_*.py")
        self.window.start_button.click()
        self.assertIn("No test file matches", self.window.statusBar().currentMessage())
        self.assertIsNone(self.window._runner)

    def test_the_table_keeps_its_rows_when_nothing_changed(self) -> None:
        writer = rp.ProgressWriter(self.progress, FILES, 1, "x", {})
        writer.file_finished(FILES[0], "ok", 1.0, 3, 0)
        self._tick()
        first_item = self.window.table.item(0, 0)
        time.sleep(0.01)
        self._tick()
        self.assertIs(self.window.table.item(0, 0), first_item)  # not rebuilt for nothing


if __name__ == "__main__":
    unittest.main()
