"""The motion check in the app (2026-12-05): `ImageMotionModule`, the Analysis tab's "Motion" button and menu, `MotionPresenter` and `MotionWindow`.
Real modules on a small dataset with a known motion (`tests/_motion_dataset.py`), measured in this process.

Checked: the quick check reads the wavelength on screen, the full check every frame; the result is saved in the session and read back; the window
shows the shift, the events and the table and goes to a clicked frame; it opens on its own only when something moved; Stop; refusals say why; its
plots carry the Sensorgram's plan bar and follow its settings and the experiment steps.
"""

from __future__ import annotations

import dataclasses
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PyQt6 import QtWidgets
from PyQt6.QtCore import QCoreApplication, QEvent, QPointF, Qt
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
    from lspr_imaging_app.image_tools.chromatic.model import ChromaticLandmarkObservation
    from lspr_imaging_app.panels.image.analysis_tab import MOTION_FULL_TEXT, MOTION_QUICK_TEXT, MOTION_SHOW_TEXT, AnalysisTab
    from lspr_imaging_app.panels.motion_plot_units import PlotUnits
    from lspr_imaging_app.panels.motion_problems import NONE_TEXT, PROBLEMS
    from lspr_imaging_app.panels.motion_step_view import JITTER, RANGE
    from lspr_imaging_app.panels.sensorgram import SensorgramPanel
    from lspr_imaging_app.plan import bar_model as bm
    from lspr_imaging_app.panels.ui_state import UiStateStore
    from lspr_imaging_app.storage.ui_state_keys import MOTION_WINDOW_SIZE, MOTION_WINDOW_VIEW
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
        self.sensorgram = SensorgramPanel(
            self.m.scan_results, self.m.roi_toolbox, self.m.dataset, self.m.selection, self.m.analysis_settings, self.m.cube_display,
            trace_in_process=False, mask=self.m.mask, experiment_plan=self.m.experiment_plan,
        )
        self.bar_controls = self.sensorgram._steps.plan_controls  # the Sensorgram's "Steps" menu
        self.presenter = app_rewrite._wire_image_motion(self.window_host, self.m, self.row, self.ui_state, self.sensorgram)
        self.window = self.presenter.window()
        self.said: list[str] = []
        self.row.status_message.connect(self.said.append)
        self.done: list[tuple] = []
        self.motion.finished.connect(lambda outcome, message: self.done.append((outcome, message)))
        self.notices: list[str] = []
        self.motion.notice.connect(self.notices.append)

    def tearDown(self) -> None:
        self.window.close()
        self.sensorgram.shutdown()
        self.motion.shutdown()
        self.m.data_checks.shutdown()
        self.m.step_table.shutdown()
        self.m.analysis_scan.shutdown()
        self.m.scan_results.shutdown()
        self.window_host.deleteLater()  # the motion window and its plot are its children: destroyed by Qt, here and now (see the plan bar tests)
        self.row.deleteLater()
        self.sensorgram.deleteLater()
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

    def test_with_a_chromatic_correction_the_reference_is_its_cube_and_the_checks_run(self) -> None:
        """Both the button and the window raised on a fitted correction (2026-12-05): no fitted model was ever there in a test."""
        self.load()
        points = ((60.0, 50.0), (250.0, 60.0), (150.0, 190.0))
        marks = [
            ChromaticLandmarkObservation(i, 2, w, x + 1.1 * k, y + 0.6 * k)
            for k, w in enumerate(made.WAVELENGTHS)
            for i, (x, y) in enumerate(points, 1)
        ]
        keys = [(c, w) for c in made.CUBES for w in made.WAVELENGTHS]
        self.m.chromatic.apply_automatic_result(sample_image_count=3, reference_key=(2, 570.0), observations=marks, image_keys=keys)
        self.assertEqual(self.motion.reference_cube(), (2, "the cube of the chromatic correction"))
        self.presenter.open()
        self.assertIn("cube 2 (the cube of the chromatic correction)", self.window.quick_button.toolTip())
        self.window.quick_button.click()
        self.wait()
        self.assertEqual(self.done[-1][0], "completed", self.done[-1])
        self.assertEqual(self.motion.view().result.run.reference_cube, 2)

    def test_the_reference_is_else_the_cube_of_the_stored_reference_frame(self) -> None:
        self.load()
        self.assertEqual(self.motion.reference_cube(), (0, "the first cube"))
        self.presenter.open()
        self.m.reference_frame.set_manual_frame(made.JUMP_CUBE, 570.0)
        self.assertEqual(self.motion.reference_cube(), (made.JUMP_CUBE, "the cube of the reference frame"))
        self.assertIn(f"cube {made.JUMP_CUBE} (the cube of the reference frame)", self.window.quick_button.toolTip())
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

    def test_the_window_shows_the_shift_the_problems_and_the_steps(self) -> None:
        x, y = self.window.curve_y.getData()
        np.testing.assert_array_equal(x, made.CUBES)
        self.assertAlmostEqual(float(y[made.JUMP_CUBE]), made.JUMP_SHIFT[1], delta=0.08)
        events = self.motion.view().events
        table = self.window.problems.table
        self.assertEqual(table.rowCount(), len(events))
        row = next(i for i, e in enumerate(events) if e.kind == motion_summary.FRAME)
        cells = [table.item(row, column).text() for column in range(4)]
        self.assertEqual(cells[:3], ["One frame out of place", str(made.FRAME_KEY[0]), "600 nm"])
        self.assertAlmostEqual(float(cells[3]), made.FRAME_SHIFT[0], delta=0.1)
        back = next(i for i, e in enumerate(events) if e.kind == motion_summary.BACK)
        self.assertEqual([table.item(back, c).text() for c in (0, 2)], [PROBLEMS[motion_summary.BACK][0], "whole cube"])
        self.assertIn("Full check", self.window.status_text())
        self.assertTrue(self.window.show_quick.isHidden())  # only one result: nothing to switch between

    def test_a_click_on_an_event_or_in_the_plot_shows_that_frame(self) -> None:
        events = self.motion.view().events
        row = next(i for i, e in enumerate(events) if e.kind == motion_summary.FRAME)
        self.window.problems.table.cellClicked.emit(row, 0)
        self.assertEqual((self.m.selection.current_cube(), self.m.selection.current_wavelength()), made.FRAME_KEY)
        self.window.go_to_nearest(2.8)
        self.assertEqual((self.m.selection.current_cube(), self.m.selection.current_wavelength()), (3, made.FRAME_KEY[1]))
        self.assertEqual(self.window.cursor.value(), 3.0)

    def test_the_per_step_view_draws_range_and_jitter_with_their_limits(self) -> None:
        self.window.view_buttons["steps"].click()
        self.assertIs(self.window.plot_stack.currentWidget(), self.window.step_view)
        self.assertEqual(self.ui_state.get(MOTION_WINDOW_VIEW), "steps")
        steps = self.motion.view().steps
        rows = self.motion.view().report.table.rows
        self.assertEqual([(s.label, s.cubes, *s.jitter_px, *s.range_px) for s in steps], [tuple(r[:6]) for r in rows])  # the report's numbers
        view = self.window.step_view
        for quantity, limit in ((RANGE, motion_summary.DRIFT_LIMIT_PX), (JITTER, motion_summary.JITTER_LIMIT_PX)):
            self.assertEqual(len(view.bars[quantity]), len(steps))
            self.assertEqual([line.value() for line in view.limit_lines[quantity]], [limit])
        moved = steps[1]  # cubes 3 - 5, with the jump
        np.testing.assert_allclose(view.bars[RANGE][1].opts["height"], moved.range_px)
        np.testing.assert_allclose(view.bars[RANGE][1].opts["x0"][0], moved.first_cube + 0.08 * 3)  # a cube covers N .. N+1, as on the plan bar
        over = [pen.width() == 2 for pen in view.bars[RANGE][1].opts["pens"]]
        self.assertEqual(over, [v > motion_summary.DRIFT_LIMIT_PX for v in moved.range_px])
        self.assertIn("3-5", view.bars[RANGE][1].toolTip())

        self.m.geometry.set_measurement_anchors(0.0, 0.0, 100.0, 0.0)
        self.m.geometry.apply_measurement_calibration(250.0, 0.0)
        self.assertEqual([line.value() for line in view.limit_lines[RANGE]], [2.5 * motion_summary.DRIFT_LIMIT_PX])
        np.testing.assert_allclose(view.bars[RANGE][1].opts["height"], 2.5 * np.array(moved.range_px))
        self.assertEqual(view.plots[RANGE].getPlotItem().getAxis("left").labelText, "Range (µm)")
        self.assertEqual(self.window.problems.table.horizontalHeaderItem(3).text(), "Moved by (µm)")
        self.m.cube_display.set_mode("time")
        self.assertEqual(view.plots[JITTER].getPlotItem().getAxis("bottom").labelText, "Time (s)")
        start, last = (self.m.dataset.cube_start_seconds(c) for c in (moved.first_cube, moved.last_cube))
        end = last + made.CUBE_MS / 1000.0  # no cube after the last one: the usual cube length
        np.testing.assert_allclose(view.bars[RANGE][1].opts["x1"][1], end - 0.08 * (end - start))
        self.assertEqual(self.window.problems.table.horizontalHeaderItem(1).text(), "Time (s)")

    def _bars(self) -> list:
        return [self.window.step_bar, *(self.window.step_view.step_bars[q] for q in (RANGE, JITTER))]

    def test_every_plot_carries_the_sensorgrams_plan_bar_and_follows_its_settings(self) -> None:
        for bar in self._bars():
            self.assertTrue(bar.item.is_shown())
            self.assertTrue(bar.item.is_locked())  # steps are edited on the Sensorgram: a click here goes to a cube
            self.assertEqual([(s.text, s.x_start) for s in bar.item.steps()], [("H2O", 0.0), ("EG", 3.0)])
            self.assertEqual(bar.item.settings(), self.bar_controls.settings())
        colours = [s.color for s in self.window.step_bar.item.steps()]
        self.assertEqual(colours, [s.color for s in self.sensorgram.plan_bar_on(made.CUBES, made.CUBES)[0]])
        _pump(lambda: False, 0.1)
        self.assertGreater(self.window.plot.getPlotItem().vb.viewRange()[1][1], float(np.nanmax(self.window.curve_x.yData)))  # room for the bar at the top

        self.bar_controls._height.setValue(bm.HEIGHT_FULL)
        self.assertTrue(all(bar.item.settings().is_full for bar in self._bars()))
        self.bar_controls._show.setChecked(False)
        self.assertFalse(any(bar.item.is_shown() for bar in self._bars()))
        self.assertTrue(self.window.plot.getPlotItem().vb.autoRangeEnabled()[1])  # the room is given back
        self.bar_controls._show.setChecked(True)
        self.assertTrue(all(bar.item.is_shown() for bar in self._bars()))

        self.m.cube_display.set_mode("time")
        seconds = self.m.dataset.cube_start_seconds(3)
        for bar in self._bars():
            self.assertAlmostEqual(bar.item.steps()[1].x_start, seconds, places=6)

    def test_a_hover_over_the_bar_gives_the_steps_text(self) -> None:
        _pump(lambda: False, 0.1)
        bar = self.window.step_bar
        view_box = self.window.plot.getPlotItem().vb
        top = view_box.viewRange()[1][1]
        at = view_box.mapViewToScene(QPointF(1.0, top - 0.001 * (top - view_box.viewRange()[1][0])))
        bar._on_mouse_moved(at)
        self.assertIn("H2O", bar.item.toolTip())
        bar._on_mouse_moved(view_box.mapViewToScene(QPointF(1.0, 0.0)))
        self.assertEqual(bar.item.toolTip(), "")

    def test_an_edited_step_renames_the_bar_and_regroups_the_numbers(self) -> None:
        series = self.motion.view().series
        view_box = self.window.plot.getPlotItem().vb
        view_box.setYRange(-5.0, 5.0, padding=0)  # the user's zoom
        self.m.experiment_plan.set_label(1, "EG 10 %")
        self.assertEqual(self.window.step_bar.item.steps()[1].text, "EG 10 %")  # at once
        self.assertTrue(_pump(lambda: self.motion.view().steps[1].label == "2: EG 10 %"))
        self.assertIs(self.motion.view().series, series)  # nothing measured again
        self.assertEqual(self.motion.view().report.table.rows[1][0], "2: EG 10 %")
        self.assertIn("EG 10 %", self.window.step_view.bars[RANGE][1].toolTip())
        np.testing.assert_allclose(view_box.viewRange()[1], [-5.0, 5.0])  # the same shifts: the zoom stays

    def test_unequal_calibration_still_gives_one_limit_line_and_the_same_verdicts(self) -> None:
        view = self.window.step_view
        marked = [[pen.width() for pen in bar.opts["pens"]] for bar in view.bars[RANGE]]
        self.m.geometry.set_measurement_anchors(0.0, 0.0, 100.0, 100.0)
        self.m.geometry.apply_measurement_calibration(250.0, 265.0)
        um = self.m.geometry.settings()
        self.assertNotAlmostEqual(um.microns_per_pixel_x, um.microns_per_pixel_y)
        mean = (um.microns_per_pixel_x + um.microns_per_pixel_y) / 2.0
        np.testing.assert_allclose([line.value() for line in view.limit_lines[RANGE]], [mean * motion_summary.DRIFT_LIMIT_PX])
        self.assertEqual([[pen.width() for pen in bar.opts["pens"]] for bar in view.bars[RANGE]], marked)  # judged in pixels, as before
        self.assertIn("mean of the x and y calibration", view.bars[RANGE][1].toolTip())
        self.m.geometry.set_display_units("px")
        self.assertEqual([line.value() for line in view.limit_lines[RANGE]], [motion_summary.DRIFT_LIMIT_PX])
        self.assertNotIn("calibration", view.bars[RANGE][1].toolTip())

    def test_a_result_with_nothing_wrong_says_so(self) -> None:
        view = self.motion.view()
        self.window.problems.set_view(dataclasses.replace(view, events=()), PlotUnits())
        self.assertEqual(self.window.problems.title.text(), NONE_TEXT)
        self.assertTrue(self.window.problems.table.isHidden())

    def test_a_double_click_on_an_axis_label_switches_the_apps_units(self) -> None:
        plot = self.window.plot.getPlotItem()
        self.window.resize(760, 640)
        _pump(lambda: False, 0.1)

        def double_click(name: str) -> None:
            at = plot.getAxis(name).label.sceneBoundingRect().center()
            self.window._on_plot_clicked(mock.Mock(button=lambda: Qt.MouseButton.LeftButton, double=lambda: True, scenePos=lambda: at))

        double_click("left")  # no calibration yet: said, nothing changes
        self.assertIn("calibration", self.said[-1])
        self.assertEqual(plot.getAxis("left").labelText, "Shift (px)")
        before = np.array(self.window.curve_y.getData()[1])
        self.m.geometry.set_measurement_anchors(0.0, 0.0, 100.0, 0.0)
        self.m.geometry.apply_measurement_calibration(250.0, 0.0)  # 2.5 um per px on both axes; calibrating switches the app to um
        self.assertEqual(plot.getAxis("left").labelText, "Shift (µm)")
        np.testing.assert_allclose(self.window.curve_y.getData()[1], 2.5 * before)
        double_click("left")
        self.assertEqual(self.m.geometry.settings().display_units, "px")
        self.assertEqual(plot.getAxis("left").labelText, "Shift (px)")
        np.testing.assert_allclose(self.window.curve_y.getData()[1], before)
        double_click("left")
        self.assertEqual(self.m.geometry.settings().display_units, "um")

        double_click("bottom")
        self.assertEqual(self.m.cube_display.effective_mode(), "time")
        self.assertEqual(plot.getAxis("bottom").labelText, "Time (s)")
        seconds = [self.m.dataset.cube_start_seconds(c) for c in made.CUBES]
        np.testing.assert_allclose(self.window.curve_y.getData()[0], seconds)
        self.window.go_to_nearest(seconds[2] + 0.4)
        self.assertEqual(self.m.selection.current_cube(), 2)
        self.assertEqual(self.window.cursor.value(), seconds[2])
        double_click("bottom")
        self.assertEqual(plot.getAxis("bottom").labelText, "Cube (#)")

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

    def test_size_and_view_are_remembered(self) -> None:
        self.window.show_view("steps")
        self.window.resize(900, 700)
        self.window.close()
        self.assertEqual(self.ui_state.get(MOTION_WINDOW_SIZE), [900, 700])
        self.assertEqual(self.ui_state.get(MOTION_WINDOW_VIEW), "steps")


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
