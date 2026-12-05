"""The motion check in the app (2026-12-05): `ImageMotionModule`, the Analysis tab's "Motion" button and menu, `MotionPresenter` and `MotionWindow`.
Real modules on a small dataset with a known motion (`tests/_motion_dataset.py`), measured in this process.

Checked: the quick check reads the wavelength on screen, the full check every frame; the result is saved in the session and read back; the window
shows the shift, the events and the table and goes to a clicked frame; it opens on its own only when something moved; Stop; refusals say why.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PyQt6 import QtWidgets
from PyQt6.QtCore import QCoreApplication, QEvent
from PyQt6.QtGui import QGuiApplication

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

_APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

try:
    from lspr_imaging_app import app_rewrite
    from lspr_imaging_app.analysis import motion_store, motion_summary
    from lspr_imaging_app.panels.image.analysis_tab import MOTION_FULL_TEXT, MOTION_QUICK_TEXT, MOTION_SHOW_TEXT, AnalysisTab
    from lspr_imaging_app.panels.ui_state import UiStateStore
    from lspr_imaging_app.storage.ui_state_keys import MOTION_WINDOW_NUMBERS, MOTION_WINDOW_SIZE
    from lspr_imaging_app.undo import undo_manager
    from tests import _motion_dataset as made
    from tests._qt_fonts import load_system_fonts
    from tests.integration.test_lspri_plan_bar import _pump
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

load_system_fonts()


class MotionAppBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._data = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._data.cleanup()

    def setUp(self) -> None:
        undo_manager.clear()
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self._tmp.name)
        self.m = app_rewrite._build_modules()
        self.m.session_autosave._suspended = True
        self.motion = self.m.image_motion
        self.motion.processes = 1
        self.row = AnalysisTab()
        self.window_host = QtWidgets.QMainWindow()
        self.ui_state = UiStateStore({})
        self.presenter = app_rewrite._wire_image_motion(self.window_host, self.m, self.row, self.ui_state)
        self.window = self.presenter.window()
        self.said: list[str] = []
        self.row.status_message.connect(self.said.append)
        self.done: list[tuple] = []
        self.motion.finished.connect(lambda outcome, message: self.done.append((outcome, message)))
        self.notices: list[str] = []
        self.motion.notice.connect(self.notices.append)

    def tearDown(self) -> None:
        self.window.close()
        self.motion.shutdown()
        self.m.data_checks.shutdown()
        self.m.step_table.shutdown()
        self.m.analysis_scan.shutdown()
        self.m.scan_results.shutdown()
        self.window_host.deleteLater()  # the motion window and its plot are its children: destroyed by Qt, here and now (see the plan bar tests)
        self.row.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self._tmp.cleanup()
        undo_manager.clear()

    def load(self) -> None:
        self.m.dataset.load_dataset(made.write_dataset(self.root))
        self.m.selection.set_cube(0)
        self.m.selection.set_wavelength(570.0)

    def wait(self, runs: int = 1) -> None:
        self.assertTrue(_pump(lambda: len(self.done) >= runs and not self.motion.is_running(), 60.0), "the motion check never finished")

    def check(self, depth: str) -> None:
        before = len(self.done)
        self.assertTrue(self.motion.run(depth, 570.0), self.notices)
        self.wait(before + 1)
        self.assertEqual(self.done[-1][0], "completed", self.done[-1])


class ModuleTests(MotionAppBase):
    def test_without_a_dataset_the_button_says_why_and_nothing_starts(self) -> None:
        self.row.motion_button.click()
        self.assertIn("Open a dataset", self.said[-1])
        self.assertFalse(self.presenter.task.is_active())
        self.assertFalse(self.window.isVisible())
        self.assertIsNone(self.motion.reference_cube())

    def test_the_quick_check_measures_the_wavelength_on_screen_and_finds_the_moved_cube(self) -> None:
        self.load()
        self.row.motion_button.click()
        self.assertTrue(self.row.is_motion_running())  # the button is the Stop meanwhile
        self.assertTrue(self.presenter.task.is_active())
        self.wait()
        self.assertFalse(self.row.is_motion_running())
        self.assertFalse(self.presenter.task.is_active())
        view = self.motion.view()
        self.assertEqual(view.result.depth, motion_store.QUICK)
        self.assertEqual({r.wavelength_nm for r in view.result.run.records}, {570.0})
        self.assertEqual([(e.kind, e.first_cube, e.last_cube) for e in view.events], [(motion_summary.BACK, made.JUMP_CUBE, made.JUMP_CUBE)])
        self.assertEqual([row[1] for row in view.report.table.rows], [3, 3])  # per experiment step
        self.assertIn("570 nm", self.said[-1])
        self.assertTrue(self.window.isVisible())  # something moved: worth a window

    def test_the_full_check_also_finds_the_single_moved_frame(self) -> None:
        self.load()
        self.check(motion_store.FULL)
        view = self.motion.view()
        self.assertEqual(len(view.result.run.records), len(made.CUBES) * len(made.WAVELENGTHS))
        frames = [(e.first_cube, e.wavelength_nm) for e in view.events if e.kind == motion_summary.FRAME]
        self.assertEqual(frames, [made.FRAME_KEY])

    def test_results_are_saved_in_the_session_and_read_back(self) -> None:
        self.load()
        self.check(motion_store.FULL)
        self.check(motion_store.QUICK)
        path = self.motion.file_path()
        self.assertEqual(path.name, motion_store.FILE_NAME)
        self.assertTrue(path.is_file())
        self.assertEqual(sorted(motion_store.read_results(path)), [motion_store.FULL, motion_store.QUICK])
        self.motion.clear()
        self.assertIsNone(self.motion.view())
        self.motion.load_saved()
        self.assertTrue(_pump(lambda: self.motion.view() is not None))
        self.assertEqual(self.motion.depths(), (motion_store.QUICK, motion_store.FULL))
        self.assertEqual(self.motion.stale_reason(), "")

    def test_another_session_has_no_result_and_going_back_reads_it_again(self) -> None:
        self.load()
        self.check(motion_store.QUICK)
        first = self.m.session_coordinator.active_session_id()
        self.m.session_coordinator.create_new("second")
        _pump(lambda: False, 0.2)
        self.assertIsNone(self.motion.view())
        self.m.session_coordinator.switch_to(first)
        self.assertTrue(_pump(lambda: self.motion.view() is not None))

    def test_a_result_measured_under_another_rotation_is_out_of_date(self) -> None:
        self.load()
        self.check(motion_store.QUICK)
        self.presenter.open()
        self.m.geometry.set_rotation(2.0)
        self.assertIn("rotate, flip or crop", self.motion.stale_reason())
        self.assertIn("Out of date", self.window.status_text())

    def test_the_reference_cube_can_be_chosen(self) -> None:
        self.load()
        self.assertEqual(self.motion.reference_cube(), (0, "the first cube"))
        self.presenter.open()
        self.window.reference_box.setValue(made.JUMP_CUBE)
        self.assertEqual(self.motion.reference_cube(), (made.JUMP_CUBE, "your choice"))
        self.check(motion_store.QUICK)
        run = self.motion.view().result.run
        self.assertEqual(run.reference_cube, made.JUMP_CUBE)
        first = next(r for r in run.records if r.cube_index == 0)
        np.testing.assert_allclose(first.motion.shift, (-made.JUMP_SHIFT[0], -made.JUMP_SHIFT[1]), atol=0.08)

    def test_stop_cancels_and_keeps_nothing_half_done(self) -> None:
        self.load()
        self.row.motion_button.click()
        self.row.motion_button.click()
        self.assertTrue(_pump(lambda: bool(self.done) and not self.motion.is_running(), 60.0))
        self.assertEqual(self.done[-1][0], "cancelled")
        self.assertIsNone(self.motion.view())
        self.assertFalse(self.motion.file_path().exists())
        self.assertIn("stopped", self.said[-1])

    def test_a_run_that_ends_after_the_session_was_left_is_not_shown(self) -> None:
        self.load()
        self.assertTrue(self.motion.run(motion_store.QUICK, 570.0))
        thread = self.motion._run._threads[-1]
        thread.join(60.0)  # finished, but its result has not reached this thread yet
        self.motion.clear()
        self.wait()
        self.assertIsNone(self.motion.view())
        self.assertEqual(self.done[-1][0], "cancelled")
        self.assertFalse(self.presenter.task.is_active())

    def test_a_result_that_cannot_be_saved_is_still_shown_and_said(self) -> None:
        self.load()
        with mock.patch("lspr_imaging_app.selection.image_motion_module.save_result", side_effect=OSError("disk full")):
            self.check(motion_store.QUICK)
        self.assertIsNotNone(self.motion.view())
        self.assertIn("disk full", self.said[-1])

    def test_a_run_started_before_the_saved_results_were_read_keeps_the_other_depth(self) -> None:
        self.load()
        self.check(motion_store.FULL)
        self.motion.clear()
        self.check(motion_store.QUICK)
        self.assertEqual(self.motion.depths(), (motion_store.QUICK, motion_store.FULL))

    def test_a_failure_is_reported(self) -> None:
        self.load()
        (self.root / "cube4_wl570.tif").unlink()
        self.assertTrue(self.motion.run(motion_store.QUICK, 570.0))
        self.wait()
        self.assertEqual(self.done[-1][0], "failed")
        self.assertIsNotNone(self.motion.failure())
        self.assertIn("failed", self.said[-1])


class WindowTests(MotionAppBase):
    def setUp(self) -> None:
        super().setUp()
        self.load()
        self.check(motion_store.FULL)
        self.presenter.open()

    def test_the_window_shows_the_shift_the_events_and_the_steps(self) -> None:
        x, y = self.window.curve_y.getData()
        np.testing.assert_array_equal(x, made.CUBES)
        self.assertAlmostEqual(float(y[made.JUMP_CUBE]), made.JUMP_SHIFT[1], delta=0.08)
        events = self.motion.view().events
        self.assertEqual(self.window.events.rowCount(), len(events))
        self.assertEqual(self.window.table.rowCount(), 2)
        self.assertIn("Full check", self.window.status_text())
        self.assertTrue(self.window.show_quick.isHidden())  # only one result: nothing to switch between

    def test_a_click_on_an_event_or_in_the_plot_shows_that_frame(self) -> None:
        events = self.motion.view().events
        row = next(i for i, e in enumerate(events) if e.kind == motion_summary.FRAME)
        self.window.events.cellClicked.emit(row, 0)
        self.assertEqual((self.m.selection.current_cube(), self.m.selection.current_wavelength()), made.FRAME_KEY)
        self.window.go_to_nearest(2.8)
        self.assertEqual((self.m.selection.current_cube(), self.m.selection.current_wavelength()), (3, made.FRAME_KEY[1]))
        self.assertEqual(self.window.cursor.value(), 3.0)

    def test_both_results_can_be_switched_between(self) -> None:
        self.check(motion_store.QUICK)
        self.assertFalse(self.window.show_quick.isHidden())
        self.assertTrue(self.window.show_quick.isChecked())
        self.window.show_full.click()
        self.assertEqual(self.motion.view().result.depth, motion_store.FULL)
        self.window.show_full.click()  # again: stays shown and checked
        self.assertTrue(self.window.show_full.isChecked())

    def test_copy_and_save_give_the_report(self) -> None:
        self.window.copy_button.click()
        self.assertIn("Image motion", QGuiApplication.clipboard().text())
        target = self.root / "report.json"
        self.window._choose_path = lambda _parent, _name: target
        saved: list[str] = []
        self.window._saved.connect(lambda path, error: saved.append(error))
        self.window.save_button.click()
        self.assertTrue(_pump(lambda: bool(saved)))
        self.assertEqual(saved, [""])
        self.assertTrue(json.loads(target.read_text(encoding="utf-8")))

    def test_size_and_fold_are_remembered(self) -> None:
        self.window.table_button.setChecked(True)
        self.window.resize(900, 700)
        self.window.close()
        self.assertEqual(self.ui_state.get(MOTION_WINDOW_SIZE), [900, 700])
        self.assertIs(self.ui_state.get(MOTION_WINDOW_NUMBERS), True)


class MenuTests(unittest.TestCase):
    def test_the_right_click_menu_offers_what_can_be_done_now(self) -> None:
        tab = AnalysisTab()
        asked: list[object] = []
        tab.motion_requested.connect(asked.append)
        tab.motion_show_requested.connect(lambda: asked.append("show"))
        try:
            menu = tab.motion_menu()
            actions = [a for a in menu.actions() if not a.isSeparator()]
            self.assertEqual([a.text() for a in actions], [MOTION_QUICK_TEXT, MOTION_FULL_TEXT, MOTION_SHOW_TEXT])
            self.assertTrue(all(not a.icon().isNull() for a in actions))
            for action in actions:
                action.trigger()
            self.assertEqual(asked, [motion_store.QUICK, motion_store.FULL, "show"])
            menu.deleteLater()
            tab.set_motion_running(True)
            running = tab.motion_menu()
            self.assertEqual([a.text() for a in running.actions() if not a.isSeparator()], [MOTION_SHOW_TEXT])
            running.deleteLater()
        finally:
            tab.deleteLater()


if __name__ == "__main__":
    unittest.main()
