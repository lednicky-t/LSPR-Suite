"""The close is timed (`quit_timing.QuitClock`) and the out-of-date check starts after the image (`ScanResultsModule.set_start_gate`) (2026-11-28).

Pinned: the four marks of a close are logged in order with `since_quit_ms`, the first before and the last after every other `aboutToQuit` slot connected
between them, and nothing is logged by the exit hook when no quit happened; a check held by the start gate does not snapshot, asks again by its own timer
(not the debounce timer), and starts as soon as the gate lets go; `ImageRenderer.read_ahead_pending` says what the gate needs (planes queued or being
read). Real Qt objects, no window, no dataset. Reasons: `apps/LSPRi/eva/docs/startup_and_close_2026-11-28.md`.
"""

from __future__ import annotations

import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

from PyQt6.QtCore import QObject, Qt, pyqtSignal  # noqa: E402
from PyQt6.QtWidgets import QApplication, QWidget  # noqa: E402

_app = QApplication.instance() or QApplication([])

try:
    from lspr_imaging_app import launch_wiring, quit_timing
    from lspr_imaging_app.analysis.scan_results import GATE_RETRY_MS, ScanResultsModule
    from lspr_imaging_app.panels.image.render import ImageRenderer
    from tests.unit.test_lspri_rewrite_scan_jobs import _plain
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise


class QuitClockTests(unittest.TestCase):
    def test_the_four_marks_come_in_order_around_the_other_slots(self) -> None:
        clock = quit_timing.QuitClock()
        order: list[str] = []
        with mock.patch.object(quit_timing, "log_event", side_effect=lambda _logger, event, *_a, **_kw: order.append(event)), \
                mock.patch.object(quit_timing.atexit, "register") as register:
            clock.connect_start(_app)
            _app.aboutToQuit.connect(lambda: order.append("a slot in between"))
            clock.connect_end(_app)
            _app.aboutToQuit.emit()
            clock.exec_returned()
            exit_hook = register.call_args.args[0]
            exit_hook()
        self.assertEqual(order, ["app.quit", "a slot in between", "app.quit_slots_done", "app.exec_returned", "app.exit"])

    def test_the_exit_hook_says_nothing_when_no_quit_happened(self) -> None:
        clock = quit_timing.QuitClock()
        with mock.patch.object(quit_timing, "log_event") as log:
            clock._on_exit()  # a start that failed before the event loop ran
        log.assert_not_called()

    def test_the_exit_line_names_the_threads_still_alive(self) -> None:
        clock = quit_timing.QuitClock()
        clock._on_quit()
        release = threading.Event()
        thread = threading.Thread(target=release.wait, name="a-test-thread", daemon=True)
        thread.start()
        try:
            with mock.patch.object(quit_timing, "log_event") as log:
                clock._on_exit()
            self.assertIn("a-test-thread", log.call_args.kwargs["threads"])
        finally:
            release.set()
            thread.join(2)


def _module(app) -> ScanResultsModule:
    module = ScanResultsModule(lambda: app.source(), scan_running=lambda: False)
    module._stored = object()
    module._path = Path("scan.h5")
    return module


class _FakeApp(QObject):
    """The two things `hide_windows_when_quitting` uses of the application, so no slot is left connected to the shared QApplication."""

    aboutToQuit = pyqtSignal()

    def __init__(self, windows) -> None:
        super().__init__()
        self._windows = windows

    def topLevelWidgets(self):
        return list(self._windows)


class HideWindowsWhenQuittingTests(unittest.TestCase):
    """2026-11-30: a floating plot window was left on screen as an empty ghost frame after the app ended (the desktop compositor keeps a window that was visible when its
    process went). Every visible window is hidden at the end of the quit, after the slots that save the window state."""

    def setUp(self) -> None:
        self.main = QWidget()
        self.floating = QWidget(self.main, Qt.WindowType.Window)  # as the LbL and S_bulk plot windows: a top-level window owned by the main window
        self.never_shown = QWidget()
        self.main.show()
        self.floating.show()
        self.app = _FakeApp([self.main, self.floating, self.never_shown])

    def tearDown(self) -> None:
        for widget in (self.main, self.floating, self.never_shown):
            widget.deleteLater()

    def test_every_visible_window_is_hidden_and_one_that_was_not_shown_is_left_alone(self) -> None:
        with mock.patch.object(launch_wiring, "log_event") as log:
            launch_wiring.hide_windows_when_quitting(self.app)
            self.app.aboutToQuit.emit()
        self.assertFalse(self.main.isVisible())
        self.assertFalse(self.floating.isVisible(), "a top-level child window is not hidden with its parent: it has to be hidden itself")
        self.assertTrue(self.floating.isHidden())
        self.assertFalse(self.never_shown.isVisible())
        self.assertEqual(log.call_args.args[1], "app.windows_hidden")
        self.assertEqual(log.call_args.kwargs["count"], 2)

    def test_it_runs_after_the_slots_connected_before_it_so_they_still_see_the_windows(self) -> None:
        seen: list[bool] = []
        self.app.aboutToQuit.connect(lambda: seen.append(self.floating.isVisible()))  # what the window-state saving slot is: connected earlier
        with mock.patch.object(launch_wiring, "log_event"):
            launch_wiring.hide_windows_when_quitting(self.app)
            self.app.aboutToQuit.emit()
        self.assertEqual(seen, [True])
        self.assertFalse(self.floating.isVisible())

    def test_a_failure_is_logged_as_a_warning_and_does_not_escape_the_slot(self) -> None:
        with mock.patch.object(launch_wiring, "log_event", side_effect=RuntimeError("boom")), self.assertLogs(launch_wiring.logger, "WARNING") as logged:
            launch_wiring.hide_windows_when_quitting(self.app)
            self.app.aboutToQuit.emit()  # an exception escaping a Qt slot would abort the process
        self.assertIn("Could not hide the windows at quit", logged.output[0])


class StartGateTests(unittest.TestCase):
    def test_a_gate_that_says_wait_holds_the_check_and_it_starts_when_the_gate_lets_go(self) -> None:
        module = _module(_plain(cubes=2))
        waiting = [True]
        module.set_start_gate(lambda: waiting[0])
        started: list[str] = []
        with mock.patch.object(module, "_start_thread", side_effect=lambda fn, name: started.append(name)):
            module._start_check()
            self.assertFalse(module.is_checking())
            self.assertEqual(started, [])
            self.assertTrue(module._gate_timer.isActive())  # asks again by its own timer ...
            self.assertEqual(module._gate_timer.interval(), GATE_RETRY_MS)
            self.assertFalse(module._timer.isActive())  # ... never the debounce timer (its interval is the debounce)
            waiting[0] = False
            module._start_check()
        self.assertTrue(module.is_checking())
        self.assertEqual(started, ["scan-results-check"])

    def test_without_a_gate_the_check_starts_at_once(self) -> None:
        module = _module(_plain(cubes=2))
        started: list[str] = []
        with mock.patch.object(module, "_start_thread", side_effect=lambda fn, name: started.append(name)):
            module._start_check()
        self.assertEqual(started, ["scan-results-check"])

    def test_a_check_held_by_the_gate_does_not_snapshot(self) -> None:
        module = _module(_plain(cubes=2))
        module.set_start_gate(lambda: True)
        with mock.patch("lspr_imaging_app.analysis.scan_results.take_snapshot") as snapshot:  # (what the GUI thread reads since 2026-12-01)
            module._start_check()
        snapshot.assert_not_called()


class ReadAheadPendingTests(unittest.TestCase):
    def test_pending_while_planes_are_queued_or_being_read(self) -> None:
        renderer = ImageRenderer(lambda cube, wl: None)
        try:
            self.assertFalse(renderer.read_ahead_pending())
            with renderer._lock:
                renderer._prefetch_queue.append((0, 500.0))
            self.assertTrue(renderer.read_ahead_pending())
            with renderer._lock:
                renderer._prefetch_queue.clear()
                renderer._reading[(0, 500.0)] = threading.Event()
            self.assertTrue(renderer.read_ahead_pending())
            with renderer._lock:
                renderer._reading.clear()
            self.assertFalse(renderer.read_ahead_pending())
        finally:
            renderer.stop()


if __name__ == "__main__":
    unittest.main()
