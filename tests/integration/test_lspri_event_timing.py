"""`event_timing`: with LSPR_EVENT_TIMING=1 a Qt event that keeps the GUI thread longer than 200 ms is logged as `gui.slow_event`, with its
type, receiver and the GUI thread's own CPU time over it, and the user's input is timed (`applog.input_timing`) with its target named
(`target_label`, `key_label`); off by default. Fake clocks for the rules, real (never shown) widgets for the input."""

from __future__ import annotations

import os
import sys
import time
import unittest
from unittest import mock

from PyQt6 import QtWidgets
from PyQt6.QtCore import QCoreApplication, QEvent, QObject, QPoint, Qt
from PyQt6.QtGui import QKeyEvent
from PyQt6.QtTest import QTest

_APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

from tests._paths import REPO_ROOT, ensure_repo_paths  # noqa: E402

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

from lspr_imaging_app import event_timing  # noqa: E402
from lspr_imaging_app.applog import last_input  # noqa: E402
from lspr_imaging_app.applog.input_timing import InputTiming  # noqa: E402
from lspr_imaging_app.event_timing import SlowEvents, install_if_requested, key_label, target_label  # noqa: E402

LOGGER = "lspr_imaging_app.event_timing"


class _Clocks:
    def __init__(self) -> None:
        self.wall = 10.0
        self.cpu = 1.0


class _Named(QObject):
    def __init__(self, name: str) -> None:
        super().__init__()
        self.setObjectName(name)


class SlowEventsTest(unittest.TestCase):
    def setUp(self) -> None:
        last_input.clear()
        self.addCleanup(last_input.clear)
        self.clocks = _Clocks()
        self.reports: list[dict] = []
        self.events = SlowEvents(200, wall=lambda: self.clocks.wall, cpu=lambda: self.clocks.cpu, report=lambda **fields: self.reports.append(fields))

    def test_an_event_followed_within_the_threshold_is_not_reported(self) -> None:
        self.events.started(QEvent.Type.Paint, _Named("a"))
        self.clocks.wall += 0.19
        self.events.started(QEvent.Type.Timer, _Named("b"))
        self.assertEqual(self.reports, [])

    def test_a_slow_event_is_reported_with_its_type_receiver_cpu_and_the_next_event(self) -> None:
        self.events.started(QEvent.Type.LayoutRequest, _Named("main window"))
        self.clocks.wall += 0.65
        self.clocks.cpu += 0.6
        self.events.started(QEvent.Type.Paint, _Named("b"))
        self.assertEqual(self.reports, [{"gap_ms": 650, "cpu_ms": 600, "qt_event": "LayoutRequest", "receiver": "_Named 'main window'", "next_qt_event": "Paint", "caller": "-",
                                         "last_input": "-"}])  # (no frame given: no Python caller; no input noted)

    def test_the_users_last_input_is_named(self) -> None:
        last_input.note("press ROIs > RoiTreeView", self.clocks.wall - 0.05)
        self.events.started(QEvent.Type.Paint, _Named("a"))
        self.clocks.wall += 0.3
        self.events.started(QEvent.Type.Timer, _Named("b"))
        self.assertEqual(self.reports[0]["last_input"], "press ROIs > RoiTreeView (50 ms before)")

    def test_the_wait_for_new_events_is_not_counted(self) -> None:
        self.events.started(QEvent.Type.Paint, _Named("a"))
        self.events.idle()  # the loop waits for events: an idle second is nobody's time
        self.clocks.wall += 1.0
        self.events.started(QEvent.Type.Timer, _Named("b"))
        self.assertEqual(self.reports, [])

    def test_a_user_event_type_without_a_name_is_named_by_number(self) -> None:
        self.events.started(QEvent.Type(QEvent.Type.User.value + 7), QObject())
        self.clocks.wall += 0.3
        self.events.started(QEvent.Type.Timer, QObject())
        self.assertEqual(self.reports[0]["qt_event"], f"type {QEvent.Type.User.value + 7}")
        self.assertEqual(self.reports[0]["receiver"], "QObject")


class _Slow(QObject):
    def event(self, event: QEvent) -> bool:  # noqa: D401 - Qt's handler
        if event.type() == QEvent.Type.User:
            end = time.perf_counter() + 0.25
            while time.perf_counter() < end:  # busy: the GUI thread's CPU counts it
                pass
            return True
        return super().event(event)


class FilterGuardTest(unittest.TestCase):
    def test_an_error_in_the_timing_turns_it_off_and_never_reaches_qt(self) -> None:
        """An exception escaping `eventFilter` aborts the process in PyQt6 (seen while this was built: a field name that clashed with `log_event`'s)."""
        events = SlowEvents()

        def broken(*_args: object) -> None:
            raise TypeError("boom")

        events.started = broken  # type: ignore[method-assign]
        owner = QObject()
        guard = event_timing._Filter(events, owner)
        target = QObject()
        target.installEventFilter(guard)
        with self.assertLogs(LOGGER, "WARNING") as logs:
            QCoreApplication.sendEvent(target, QEvent(QEvent.Type.User))
            QCoreApplication.sendEvent(target, QEvent(QEvent.Type.User))  # off now: no second warning
        self.assertEqual(len(logs.records), 1)


def _docked(title: str, widget: QtWidgets.QWidget) -> QtWidgets.QMainWindow:
    """A main window (never shown) with `widget` in a dock titled `title`."""
    window = QtWidgets.QMainWindow()
    window.setWindowTitle("LSPR Imaging")
    dock = QtWidgets.QDockWidget(title, window)
    holder = QtWidgets.QWidget(dock)
    QtWidgets.QVBoxLayout(holder).addWidget(widget)
    dock.setWidget(holder)
    window.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, dock)
    return window


class TargetLabelTest(unittest.TestCase):
    def test_a_button_in_a_dock_is_named_by_dock_class_and_text(self) -> None:
        button = QtWidgets.QToolButton()
        button.setText("&Points")
        window = _docked("Sensorgram", button)
        self.assertEqual(target_label(button), "Sensorgram > QToolButton 'Points'")
        icon_only = QtWidgets.QToolButton()
        icon_only.setToolTip("Show the dots\n\nmore text")
        window.centralWidget() or window.setCentralWidget(icon_only)
        self.assertEqual(target_label(icon_only), "LSPR Imaging > QToolButton 'Show the dots'")  # no dock: the window's title

    def test_a_click_on_a_tables_viewport_names_the_table(self) -> None:
        table = QtWidgets.QTableWidget(3, 3)
        table.setObjectName("roiTable")
        self.window = _docked("ROIs", table)  # (kept: the dock must outlive the label lookup)
        self.assertEqual(target_label(table.viewport()), "ROIs > QTableWidget 'roiTable'")

    def test_keys_are_named_but_typed_text_never(self) -> None:
        field = QtWidgets.QLineEdit()
        table = QtWidgets.QTableWidget(2, 2)
        self.window = _docked("ROIs", QtWidgets.QWidget())
        typed = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_S, Qt.KeyboardModifier.ShiftModifier, "S")
        self.assertEqual(key_label(field, typed), "typing in QLineEdit")
        undo = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier, "\x1a")
        self.assertEqual(key_label(table, undo), "Ctrl+Z in QTableWidget")
        self.assertEqual(key_label(field, undo), "Ctrl+Z in QLineEdit")  # a shortcut in a field is not typing
        shift = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Shift, Qt.KeyboardModifier.ShiftModifier)
        self.assertIsNone(key_label(table, shift))


class _Recorder:
    def __init__(self) -> None:
        self.records: list[tuple[str, dict]] = []

    def __call__(self, event: str, **fields: object) -> None:
        self.records.append((event, fields))


class RealInputTest(unittest.TestCase):
    """Simulated input sent straight to (never shown) widgets through Qt, as Qt marks the user's own: one interaction per click."""

    def setUp(self) -> None:
        last_input.clear()
        self.addCleanup(last_input.clear)
        self.recorder = _Recorder()
        self.owner = QObject()  # (kept: the filter is its child and dies with it)
        self.filter = event_timing._Filter(SlowEvents(), self.owner, InputTiming(report=self.recorder))

    def _watch(self, *objects: QObject) -> None:
        for watched in objects:
            watched.installEventFilter(self.filter)
            self.addCleanup(watched.removeEventFilter, self.filter)

    def test_a_click_is_one_interaction_with_its_target_and_the_last_input(self) -> None:
        button = QtWidgets.QPushButton("Scan")
        self.window = _docked("Analysis", button)  # (kept: the dock names the target)
        self._watch(button, button.parentWidget())  # the press also travels to the parent when ignored: still one input
        clicks: list[bool] = []
        button.clicked.connect(lambda _checked=False: clicks.append(True))
        QTest.mouseClick(button, Qt.MouseButton.LeftButton)
        self.assertEqual(clicks, [True])
        self.filter.idle()  # the loop waits: the click's first answer
        self.assertTrue(last_input.describe(time.perf_counter()).startswith("press Analysis > QPushButton 'Scan' ("))
        time.sleep(0.35)  # past the settle time
        QCoreApplication.sendEvent(button, QEvent(QEvent.Type.User))  # any later event the filter sees closes it
        interactions = [fields for name, fields in self.recorder.records if name == "gui.interaction"]
        self.assertEqual(len(interactions), 1, self.recorder.records)
        self.assertEqual(interactions[0]["target"], "Analysis > QPushButton 'Scan'")
        self.assertEqual(interactions[0]["kind"], "press")
        self.assertEqual(interactions[0]["ended"], "settled")

    def test_a_drag_is_reported(self) -> None:
        area = QtWidgets.QWidget()
        area.resize(200, 200)
        self._watch(area)
        QTest.mousePress(area, Qt.MouseButton.LeftButton, pos=QPoint(10, 10))
        self.filter.idle()
        for x in (20, 40, 60):
            QTest.mouseMove(area, QPoint(x, 10))  # (QTest remembers the pressed button: a drag move)
            self.filter.idle()
        QTest.mouseRelease(area, Qt.MouseButton.LeftButton, pos=QPoint(60, 10))
        self.filter.idle()
        drags = [fields for name, fields in self.recorder.records if name == "gui.drag"]
        self.assertEqual(len(drags), 1, self.recorder.records)
        self.assertEqual(drags[0]["moves"], 3)
        self.assertEqual(drags[0]["target"], "QWidget")


class InstallTest(unittest.TestCase):
    def test_off_unless_asked(self) -> None:
        with mock.patch.dict(os.environ, {event_timing.ENV: ""}):
            self.assertIsNone(install_if_requested(_APP))

    def test_a_real_slow_event_is_logged(self) -> None:
        with mock.patch.dict(os.environ, {event_timing.ENV: "1"}):
            events = install_if_requested(_APP)
        self.assertIsNotNone(events)
        slow = _Slow()
        slow.setObjectName("slow one")
        with self.assertLogs(LOGGER, "DEBUG") as logs:
            QCoreApplication.sendEvent(slow, QEvent(QEvent.Type.User))
            QCoreApplication.sendEvent(QObject(), QEvent(QEvent.Type.User))  # the next event: its start ends the slow one's time
        records = [r for r in logs.records if getattr(r, "lspr_event", None) == "gui.slow_event"]
        self.assertEqual(len(records), 1, [r.getMessage() for r in logs.records])
        fields = records[0].lspr_fields
        self.assertEqual(fields["qt_event"], "User")
        self.assertEqual(fields["receiver"], "_Slow 'slow one'")
        self.assertGreaterEqual(fields["gap_ms"], 250)
        self.assertGreater(fields["cpu_ms"], 150)  # busy, not waiting
        self.assertTrue(fields["caller"].startswith(f"{__name__}.InstallTest.test_a_real_slow_event_is_logged:"), fields["caller"])  # the line that sent it
        # (the filter stays installed on the shared test QApplication; it only times, and this file runs in its own process)


if __name__ == "__main__":
    unittest.main()
