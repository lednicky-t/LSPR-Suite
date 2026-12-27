"""`event_timing` (2026-12-27): with LSPR_EVENT_TIMING=1 a Qt event that keeps the GUI thread longer than 200 ms is logged as `gui.slow_event`, with its
type, receiver and the GUI thread's own CPU time over it; off by default. Fake clocks for the rules, one real slow event through Qt."""

from __future__ import annotations

import os
import sys
import time
import unittest
from unittest import mock

from PyQt6 import QtWidgets
from PyQt6.QtCore import QCoreApplication, QEvent, QObject

_APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

from tests._paths import REPO_ROOT, ensure_repo_paths  # noqa: E402

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

from lspr_imaging_app import event_timing  # noqa: E402
from lspr_imaging_app.event_timing import SlowEvents, install_if_requested  # noqa: E402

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
        self.assertEqual(self.reports, [{"gap_ms": 650, "cpu_ms": 600, "qt_event": "LayoutRequest", "receiver": "_Named 'main window'", "next_qt_event": "Paint", "caller": "-"}])  # (no frame given: no Python caller)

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
