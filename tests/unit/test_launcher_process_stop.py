"""Stopping an app from the Suite Launcher (`suite_launcher/process_stop.py`): it is asked to close, forced only after the user says so, and an end the
user asked for is not reported as a crash. Fake processes and a fake clock; one test walks a real process tree (no windows are made)."""

from __future__ import annotations

import os
import subprocess
import sys
import time
import unittest
from unittest import mock

from tests._paths import ensure_repo_paths

ensure_repo_paths()

from PyQt6 import QtWidgets  # noqa: E402
from PyQt6.QtWidgets import QMessageBox  # noqa: E402

from suite_launcher import process_stop  # noqa: E402
from suite_launcher.app import MainWindow  # noqa: E402
from suite_launcher.targets import TARGETS  # noqa: E402

_APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


class FakeProcess:
    def __init__(self, pid: int = 4242) -> None:
        self.pid = pid
        self.returncode: int | None = None

    def poll(self) -> int | None:
        return self.returncode


class Clock:
    now = 100.0

    def __call__(self) -> float:
        return self.now


def _named(pids: list[int]) -> str:
    """`pids` with their program names (Windows `tasklist`), for a failure message: "7916 python.exe, 8956 conhost.exe". A process gone by now reads "(gone)"."""
    names = []
    for pid in pids:
        found = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"], capture_output=True, text=True, check=False, creationflags=subprocess.CREATE_NO_WINDOW,
        ).stdout.strip()
        names.append(f"{pid} {found.split(',')[0].strip(chr(34))}" if found.startswith('"') else f"{pid} (gone)")
    return ", ".join(names)


class AppStopTests(unittest.TestCase):
    def setUp(self) -> None:
        self.clock, self.process = Clock(), FakeProcess()
        self.asked: list[int] = []
        self.forced: list[int] = []
        self.stop = process_stop.AppStop(
            [self.process], clock=self.clock, ask=lambda p, _asked: self.asked.append(p.pid), force=lambda p: self.forced.append(p.pid),
        )

    def test_it_asks_at_once_and_never_forces_by_itself(self) -> None:
        self.assertEqual(self.asked, [4242])
        self.clock.now += process_stop.CLOSE_GRACE_S - 0.1
        self.assertEqual(self.stop.state(), process_stop.CLOSING)
        self.clock.now += 3600.0
        self.assertEqual(self.stop.state(), process_stop.OVERDUE)
        self.assertEqual(self.forced, [])

    def test_an_app_that_closes_is_done(self) -> None:
        self.process.returncode = 0
        self.assertEqual(self.stop.state(), process_stop.DONE)
        self.assertEqual((self.stop.forced, self.stop.exit_codes_after_closing()), ([], []))

    def test_a_bad_exit_code_after_closing_is_kept_to_be_told(self) -> None:
        self.process.returncode = 3
        self.assertEqual(self.stop.exit_codes_after_closing(), [3])

    def test_force_ends_it_or_says_it_failed(self) -> None:
        self.stop.force()
        self.assertEqual(self.forced, [4242])
        self.assertEqual(self.stop.state(), process_stop.FORCING)
        self.clock.now += process_stop.FORCE_WAIT_S
        self.assertEqual(self.stop.state(), process_stop.FAILED)
        self.process.returncode = 1
        self.assertEqual(self.stop.state(), process_stop.DONE)
        self.assertEqual(self.stop.exit_codes_after_closing(), [])  # a forced end's code says nothing

    @unittest.skipUnless(os.name == "nt", "the process tree is walked on Windows only")
    def test_the_tree_of_a_process_holds_what_it_started(self) -> None:
        child = "import subprocess, sys; subprocess.run([sys.executable, '-c', 'import time; time.sleep(60)'])"
        process = subprocess.Popen([sys.executable, "-c", child], creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            deadline = time.monotonic() + 30.0
            while len(process_stop.process_tree(process.pid)) < 2 and time.monotonic() < deadline:
                time.sleep(0.05)
            tree = process_stop.process_tree(process.pid)
            started = _named(tree)  # named now, while they run: after the stop they are gone
            self.assertEqual(tree[0], process.pid)
            self.assertGreaterEqual(len(tree), 2, f"started: {started}")
        finally:
            process_stop.force_stop(process)
            process.wait(timeout=30.0)
        deadline = time.monotonic() + 30.0
        while any(len(process_stop.process_tree(pid)) > 1 for pid in tree) and time.monotonic() < deadline:
            time.sleep(0.05)
        left = process_stop.process_tree(process.pid)
        self.assertEqual(left, [process.pid], f"left under the stopped process: {_named(left[1:])}; the tree before the stop: {started}")


class LauncherStopTests(unittest.TestCase):
    def setUp(self) -> None:
        self.window = MainWindow()
        self.target = TARGETS[0]
        self.card = self.window.cards[self.target.key]
        self.process = FakeProcess()
        self.window._processes_by_key[self.target.key] = [self.process]
        self.window._process_launch_started_at[self.target.key] = 0.0
        self.window._process_output_tail[self.target.key] = []
        self.card.set_running(True)
        self.clock = Clock()
        real = process_stop.AppStop
        self.forced: list[int] = []
        maker = mock.patch.object(
            process_stop, "AppStop", lambda processes: real(processes, clock=self.clock, ask=lambda *_: None, force=lambda p: self.forced.append(p.pid)),
        )
        maker.start()
        self.addCleanup(maker.stop)
        self.critical = mock.patch.object(QMessageBox, "critical").start()
        self.information = mock.patch.object(QMessageBox, "information").start()
        self.addCleanup(mock.patch.stopall)
        self.window.handle_launch_request(self.target)  # the Kill button of a running app

    def tearDown(self) -> None:
        self.window._stop_timer.stop()
        self.window.close()
        self.window.deleteLater()

    def test_an_app_stopped_by_the_user_is_not_reported_as_a_crash(self) -> None:
        self.window._refresh_running_app_statuses()
        self.assertEqual(self.card.button.text(), "Closing...")  # the poll does not turn it back into "running"
        self.process.returncode = 1
        self.window._refresh_running_app_statuses()  # the poll may see the end first
        self.window._tick_stops()
        self.critical.assert_not_called()
        self.assertIn("closed when asked, but ended with exit code 1", self.information.call_args.args[2])
        self.assertEqual((self.window._stops, self.window._stop_requested), ({}, set()))
        self.assertFalse(self.card._running)

    def test_a_second_press_while_closing_does_nothing(self) -> None:
        stop = self.window._stops[self.target.key][1]
        self.window.handle_launch_request(self.target)
        self.assertIs(self.window._stops[self.target.key][1], stop)

    def test_left_running_after_the_question_stays_running_and_a_later_crash_is_reported(self) -> None:
        self.clock.now += process_stop.CLOSE_GRACE_S
        with mock.patch.object(self.window, "_confirm_force_stop", return_value=False) as question:
            self.window._tick_stops()
            self.window._tick_stops()
        question.assert_called_once()
        self.assertEqual(self.forced, [])
        self.assertEqual(self.card.button.text(), "Kill")
        self.process.returncode = 5
        self.window._refresh_running_app_statuses()
        self.critical.assert_called_once()

    def test_force_stop_happens_only_after_the_user_confirms(self) -> None:
        self.clock.now += process_stop.CLOSE_GRACE_S
        with mock.patch.object(self.window, "_confirm_force_stop", return_value=True):
            self.window._tick_stops()
        self.assertEqual(self.forced, [self.process.pid])
        self.process.returncode = 1
        self.window._tick_stops()
        self.critical.assert_not_called()
        self.assertIn("force stopped", self.information.call_args.args[2])


if __name__ == "__main__":
    unittest.main()
