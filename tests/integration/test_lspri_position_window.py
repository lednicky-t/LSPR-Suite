"""The position check in the app (2026-12-05): `PositionCheckModule`, the Corrections tab's "Position" button and menu, `PositionPresenter` and `PositionWindow`.
Real modules on a small dataset with a known position (`tests/_position_dataset.py`), measured in this process.

Checked: the check reads every frame (the quick check was retired 2026-12-06); the result is saved in the session and read back (an old quick
result is kept in the file, not shown); the window shows the position per cube and per step with the limits, the state in its title, and goes to
a clicked cube; it opens on its own only when something moved; Stop; refusals say why; its plots carry the Sensorgram's plan bar and follow its
settings and the experiment steps.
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
    from lspr_imaging_app.analysis import position_store, position_summary
    from lspr_imaging_app.image_tools.chromatic.model import ChromaticLandmarkObservation
    from lspr_imaging_app.panels.image.position_group import GRID_TEXT, POSITION_RUN_TEXT, POSITION_SHOW_TEXT, PositionGroup
    from lspr_imaging_app.panels.position_step_view import JITTER, RANGE
    from lspr_imaging_app.panels.sensorgram import SensorgramPanel
    from lspr_imaging_app.plan import bar_model as bm
    from lspr_imaging_app.panels.ui_state import UiStateStore
    from lspr_imaging_app.storage.ui_state_keys import POSITION_EVERY, POSITION_GRID, POSITION_SECONDS_PER_FRAME, POSITION_WINDOW_SIZE, POSITION_WINDOW_VIEW
    from lspr_imaging_app.undo import undo_manager
    from tests import _position_dataset as made
    from tests._qt_fonts import load_system_fonts
    from tests.integration.test_lspri_plan_bar import _pump
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

load_system_fonts()


class PositionAppBase(unittest.TestCase):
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
        self.position = self.m.position_check
        self.position.processes = 1
        self.row = PositionGroup()
        self.window_host = QtWidgets.QMainWindow()
        self.ui_state = UiStateStore({})
        self.sensorgram = SensorgramPanel(
            self.m.scan_results, self.m.roi_toolbox, self.m.dataset, self.m.selection, self.m.analysis_settings, self.m.cube_display,
            trace_in_process=False, mask=self.m.mask, experiment_plan=self.m.experiment_plan,
        )
        self.bar_controls = self.sensorgram._steps.plan_controls  # the Sensorgram's "Steps" menu
        self.presenter = app_rewrite._wire_position_check(self.window_host, self.m, self.row, self.ui_state, self.sensorgram)
        self.row.set_density(1)  # most tests here check the engine on every frame; the density has its own tests (DensityTests)
        self.window = self.presenter.window()
        self.said: list[str] = []
        self.row.status_message.connect(self.said.append)
        self.done: list[tuple] = []
        self.position.finished.connect(lambda outcome, message: self.done.append((outcome, message)))
        self.notices: list[str] = []
        self.position.notice.connect(self.notices.append)

    def tearDown(self) -> None:
        self.window.close()
        self.sensorgram.shutdown()
        self.position.shutdown()
        self.m.data_checks.shutdown()
        self.m.step_table.shutdown()
        self.m.analysis_scan.shutdown()
        self.m.scan_results.shutdown()
        self.window_host.deleteLater()  # the position window and its plot are its children: destroyed by Qt, here and now (see the plan bar tests)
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
        self.assertTrue(_pump(lambda: len(self.done) >= runs and not self.position.is_running(), 60.0), "the position check never finished")

    def check(self) -> None:
        before = len(self.done)
        self.assertTrue(self.position.run(1), self.notices)
        self.wait(before + 1)
        self.assertEqual(self.done[-1][0], "completed", self.done[-1])


class ModuleTests(PositionAppBase):
    def test_without_a_dataset_the_button_says_why_and_nothing_starts(self) -> None:
        self.row.position_button.click()
        self.assertIn("Open a dataset", self.said[-1])
        self.assertFalse(self.presenter.task.is_active())
        self.assertFalse(self.window.isVisible())
        self.assertIsNone(self.position.reference_cube())

    def test_a_click_measures_every_frame_and_finds_the_moved_cube(self) -> None:
        self.load()
        self.row.position_button.click()
        self.assertTrue(self.row.is_position_running())  # the button is the Stop meanwhile
        self.assertTrue(self.presenter.task.is_active())
        self.wait()
        self.assertFalse(self.row.is_position_running())
        self.assertFalse(self.presenter.task.is_active())
        view = self.position.view()
        self.assertEqual(view.result.depth, position_store.FULL)
        self.assertEqual(len(view.result.run.records), len(made.CUBES) * len(made.WAVELENGTHS))
        self.assertIn((position_summary.BACK, made.JUMP_CUBE, made.JUMP_CUBE), [(e.kind, e.first_cube, e.last_cube) for e in view.events])
        self.assertEqual([row[1] for row in view.report.table.rows], [3, 3])  # per experiment step
        self.assertIn("Position check", self.said[-1])
        self.assertTrue(self.window.isVisible())  # something moved: worth a window

    def test_the_full_check_also_finds_the_single_moved_frame(self) -> None:
        self.load()
        self.check()
        view = self.position.view()
        self.assertEqual(len(view.result.run.records), len(made.CUBES) * len(made.WAVELENGTHS))
        frames = [(e.first_cube, e.wavelength_nm) for e in view.events if e.kind == position_summary.FRAME]
        self.assertEqual(frames, [made.FRAME_KEY])

    def test_results_are_saved_in_the_session_and_read_back(self) -> None:
        self.load()
        self.check()
        path = self.position.file_path()
        self.assertEqual(path.name, position_store.FILE_NAME)
        self.assertTrue(path.is_file())
        self.assertEqual(sorted(position_store.read_results(path)), [position_store.FULL])
        self.position.clear()
        self.assertIsNone(self.position.view())
        self.position.load_saved()
        self.assertTrue(_pump(lambda: self.position.view() is not None))
        self.assertEqual(self.position.stale_reason(), "")

    def test_another_session_has_no_result_and_going_back_reads_it_again(self) -> None:
        self.load()
        self.check()
        first = self.m.session_coordinator.active_session_id()
        self.m.session_coordinator.create_new("second")
        _pump(lambda: False, 0.2)
        self.assertIsNone(self.position.view())
        self.m.session_coordinator.switch_to(first)
        self.assertTrue(_pump(lambda: self.position.view() is not None))

    def test_a_result_measured_under_another_rotation_is_out_of_date(self) -> None:
        self.load()
        self.check()
        self.presenter.open()
        self.m.geometry.set_rotation(2.0)
        self.assertIn("rotate, flip or crop", self.position.stale_reason())
        self.assertIn("out of date", self.window.status_text())
        self.assertIn("out of date", self.window.windowTitle())

    def test_with_a_chromatic_correction_the_checks_run_against_the_reference_frame_not_the_correction_cube(self) -> None:
        """Both the button and the window raised on a fitted correction (2026-12-05): no fitted model was ever there in a test. Since 2026-12-06 the
        reference is the reference frame's cube, whatever cube the correction was fitted on."""
        self.load()
        points = ((60.0, 50.0), (250.0, 60.0), (150.0, 190.0))
        marks = [
            ChromaticLandmarkObservation(i, 2, w, x + 1.1 * k, y + 0.6 * k)
            for k, w in enumerate(made.WAVELENGTHS)
            for i, (x, y) in enumerate(points, 1)
        ]
        keys = [(c, w) for c in made.CUBES for w in made.WAVELENGTHS]
        self.m.chromatic.apply_automatic_result(sample_image_count=3, reference_key=(2, 570.0), observations=marks, image_keys=keys)
        self.assertEqual(self.position.reference_cube(), (0, "the first cube"))  # no reference frame yet: the correction's cube does not count
        self.m.reference_frame.set_manual_frame(made.JUMP_CUBE, 570.0)
        self.assertNotEqual(made.JUMP_CUBE, 2)
        self.assertEqual(self.position.reference_cube(), (made.JUMP_CUBE, "the cube of the reference frame"))
        self.presenter.open()
        self.assertIn(f"cube {made.JUMP_CUBE} (the cube of the reference frame)", self.window.run_button.toolTip())
        self.window.run_button.click()
        self.wait()
        self.assertEqual(self.done[-1][0], "completed", self.done[-1])
        self.assertEqual(self.position.view().result.run.reference_cube, made.JUMP_CUBE)

    def test_a_result_is_out_of_date_when_the_reference_frame_moves_to_another_cube(self) -> None:
        self.load()
        self.presenter.open()
        self.check()
        self.assertEqual(self.position.stale_reason(), "")
        self.m.reference_frame.set_manual_frame(made.JUMP_CUBE, 570.0)
        self.assertIn("reference frame is now in cube", self.position.stale_reason())

    def test_the_reference_is_else_the_cube_of_the_stored_reference_frame(self) -> None:
        self.load()
        self.assertEqual(self.position.reference_cube(), (0, "the first cube"))
        self.presenter.open()
        self.m.reference_frame.set_manual_frame(made.JUMP_CUBE, 570.0)
        self.assertEqual(self.position.reference_cube(), (made.JUMP_CUBE, "the cube of the reference frame"))
        self.assertIn(f"cube {made.JUMP_CUBE} (the cube of the reference frame)", self.window.run_button.toolTip())
        self.check()
        run = self.position.view().result.run
        self.assertEqual(run.reference_cube, made.JUMP_CUBE)
        first = next(r for r in run.records if r.cube_index == 0)
        np.testing.assert_allclose(first.position.shift, (-made.JUMP_SHIFT[0], -made.JUMP_SHIFT[1]), atol=0.08)

    def test_stop_cancels_and_keeps_nothing_half_done(self) -> None:
        self.load()
        self.row.position_button.click()
        self.row.position_button.click()
        self.assertTrue(_pump(lambda: bool(self.done) and not self.position.is_running(), 60.0))
        self.assertEqual(self.done[-1][0], "cancelled")
        self.assertIsNone(self.position.view())
        self.assertFalse(self.position.file_path().exists())
        self.assertIn("stopped", self.said[-1])

    def test_a_run_that_ends_after_the_session_was_left_is_not_shown(self) -> None:
        self.load()
        self.assertTrue(self.position.run())
        thread = self.position._run._threads[-1]
        thread.join(60.0)  # finished, but its result has not reached this thread yet
        self.position.clear()
        self.wait()
        self.assertIsNone(self.position.view())
        self.assertEqual(self.done[-1][0], "cancelled")
        self.assertFalse(self.presenter.task.is_active())

    def test_a_result_that_cannot_be_saved_is_still_shown_and_said(self) -> None:
        self.load()
        with mock.patch("lspr_imaging_app.selection.position_check_module.save_result", side_effect=OSError("disk full")):
            self.check()
        self.assertIsNotNone(self.position.view())
        self.assertIn("disk full", self.said[-1])

    def test_an_old_quick_result_stays_in_the_file_but_is_not_shown(self) -> None:
        """The quick check was retired on 2026-12-06: a quick group an older file holds is kept (raw results are never dropped) and not shown."""
        self.load()
        self.check()
        path = self.position.file_path()
        stored = position_store.read_results(path)[position_store.FULL]
        path.unlink()
        position_store.save_result(path, dataclasses.replace(stored, depth=position_store.QUICK))
        self.position.clear()
        self.position.load_saved()
        _pump(lambda: False, 0.5)
        self.assertIsNone(self.position.view())
        self.check()
        self.assertEqual(sorted(position_store.read_results(path)), [position_store.FULL, position_store.QUICK])
        self.assertEqual(self.position.view().result.depth, position_store.FULL)

    def test_a_failure_is_reported(self) -> None:
        self.load()
        (self.root / "cube4_wl570.tif").unlink()
        self.assertTrue(self.position.run())
        self.wait()
        self.assertEqual(self.done[-1][0], "failed")
        self.assertIsNotNone(self.position.failure())
        self.assertIn("failed", self.said[-1])


class WindowTests(PositionAppBase):
    def setUp(self) -> None:
        super().setUp()
        self.load()
        self.check()
        self.presenter.open()

    def test_the_window_shows_the_position_per_cube_marks_only_what_a_correction_cannot_fix_and_has_no_status_lines(self) -> None:
        x, y = self.window.curve_y.getData()
        np.testing.assert_array_equal(x, made.CUBES)
        self.assertAlmostEqual(float(y[made.JUMP_CUBE]), made.JUMP_SHIFT[1], delta=0.08)
        series = self.position.view().series
        marked_x = self.window.marks.getData()[0]
        np.testing.assert_array_equal(marked_x, np.asarray(series.cubes)[np.asarray(series.flagged, dtype=bool)])  # flagged frames only, not the jump
        self.assertNotIn(float(made.JUMP_CUBE), list(marked_x))
        self.assertEqual(self.window.status_text(), "")  # a current result: the title is the plain name
        self.assertEqual(self.window.windowTitle(), "Position check")
        self.assertFalse(hasattr(self.window, "problems"))
        self.assertFalse(hasattr(self.window, "status_label"))
        self.assertEqual([b.text() for b in self.window.view_buttons.values()], ["Per cube", "Per step"])
        self.assertIn("px", self.window.limit_lines[0].label.textItem.toPlainText())

    def test_the_shift_plot_has_the_drift_limit_on_both_sides_and_in_view(self) -> None:
        """Two dashed lines at +/- the drift limit, in the plot's length unit (2026-12-06); the plot's range keeps them in view."""
        limit = position_summary.DRIFT_LIMIT_PX
        lines = self.window.limit_lines
        self.assertTrue(all(line.isVisible() for line in lines))
        np.testing.assert_allclose([line.value() for line in lines], [limit, -limit])
        view_box = self.window.plot.getPlotItem().vb
        low, high = view_box.viewRange()[1]
        self.assertLessEqual(low, -limit)
        self.assertGreaterEqual(high, limit)
        self.m.geometry.set_measurement_anchors(0.0, 0.0, 100.0, 100.0)
        self.m.geometry.apply_measurement_calibration(250.0, 265.0)
        um = self.m.geometry.settings()
        mean = (um.microns_per_pixel_x + um.microns_per_pixel_y) / 2.0
        np.testing.assert_allclose([line.value() for line in lines], [mean * limit, -mean * limit])
        self.assertIn("µm", lines[0].label.textItem.toPlainText())
        self.m.geometry.set_display_units("px")
        np.testing.assert_allclose([line.value() for line in lines], [limit, -limit])

    def test_a_click_in_the_plot_shows_that_cube(self) -> None:
        self.window.go_to_nearest(2.8)
        self.assertEqual(self.m.selection.current_cube(), 3)
        self.assertEqual(self.window.cursor.value(), 3.0)

    def test_the_per_step_view_draws_range_and_jitter_with_their_limits(self) -> None:
        self.window.view_buttons["steps"].click()
        self.assertIs(self.window.plot_stack.currentWidget(), self.window.step_view)
        self.assertEqual(self.ui_state.get(POSITION_WINDOW_VIEW), "steps")
        steps = self.position.view().steps
        rows = self.position.view().report.table.rows
        self.assertEqual(  # the report's numbers, r included
            [(s.label, s.cubes, *s.jitter_px, s.jitter_r_px, *s.range_px, s.range_r_px) for s in steps], [tuple(r[:8]) for r in rows])
        self.assertEqual(self.position.view().report.table.headers[4], "Jitter r (px)")
        view = self.window.step_view
        for quantity, limit in ((RANGE, position_summary.DRIFT_LIMIT_PX), (JITTER, position_summary.JITTER_LIMIT_PX)):
            self.assertEqual(len(view.bars[quantity]), len(steps))
            self.assertEqual([line.value() for line in view.limit_lines[quantity]], [limit])
            self.assertTrue(view.limit_lines[quantity][0].label.textItem.toPlainText().endswith("px"))  # the unit, not only the value
        moved = steps[1]  # cubes 3 - 5, with the jump
        np.testing.assert_allclose(view.bars[RANGE][1].opts["height"], (*moved.range_px, moved.range_r_px))  # x, y and r
        self.assertGreaterEqual(moved.range_r_px, max(moved.range_px))  # a distance in the plane is never shorter than along one axis
        self.assertLessEqual(moved.range_r_px, float(np.hypot(*moved.range_px)) + 1e-9)
        np.testing.assert_allclose(view.bars[JITTER][1].opts["height"], (*moved.jitter_px, np.hypot(*moved.jitter_px)))
        np.testing.assert_allclose(view.bars[RANGE][1].opts["x0"][0], moved.first_cube + 0.08 * 3)  # a cube covers N .. N+1, as on the plan bar
        over = [pen.width() == 2 for pen in view.bars[RANGE][1].opts["pens"]]
        self.assertEqual(over, [v > position_summary.DRIFT_LIMIT_PX for v in (*moved.range_px, moved.range_r_px)])
        self.assertIn("3-5", view.bars[RANGE][1].toolTip())

        self.m.geometry.set_measurement_anchors(0.0, 0.0, 100.0, 0.0)
        self.m.geometry.apply_measurement_calibration(250.0, 0.0)
        self.assertEqual([line.value() for line in view.limit_lines[RANGE]], [2.5 * position_summary.DRIFT_LIMIT_PX])
        np.testing.assert_allclose(view.bars[RANGE][1].opts["height"], 2.5 * np.array((*moved.range_px, moved.range_r_px)))
        self.assertEqual(view.plots[RANGE].getPlotItem().getAxis("left").labelText, "Range (µm)")
        self.m.cube_display.set_mode("time")
        self.assertEqual(view.plots[JITTER].getPlotItem().getAxis("bottom").labelText, "Time (s)")
        start, last = (self.m.dataset.cube_start_seconds(c) for c in (moved.first_cube, moved.last_cube))
        end = last + made.CUBE_MS / 1000.0  # no cube after the last one: the usual cube length
        np.testing.assert_allclose(view.bars[RANGE][1].opts["x1"][-1], end - 0.08 * (end - start))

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
        series = self.position.view().series
        view_box = self.window.plot.getPlotItem().vb
        view_box.setYRange(-5.0, 5.0, padding=0)  # the user's zoom
        self.m.experiment_plan.set_label(1, "EG 10 %")
        self.assertEqual(self.window.step_bar.item.steps()[1].text, "EG 10 %")  # at once
        self.assertTrue(_pump(lambda: self.position.view().steps[1].label == "2: EG 10 %"))
        self.assertIs(self.position.view().series, series)  # nothing measured again
        self.assertEqual(self.position.view().report.table.rows[1][0], "2: EG 10 %")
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
        np.testing.assert_allclose([line.value() for line in view.limit_lines[RANGE]], [mean * position_summary.DRIFT_LIMIT_PX])
        self.assertEqual([[pen.width() for pen in bar.opts["pens"]] for bar in view.bars[RANGE]], marked)  # judged in pixels, as before
        self.assertIn("mean of the x and y calibration", view.bars[RANGE][1].toolTip())
        self.m.geometry.set_display_units("px")
        self.assertEqual([line.value() for line in view.limit_lines[RANGE]], [position_summary.DRIFT_LIMIT_PX])
        self.assertNotIn("calibration", view.bars[RANGE][1].toolTip())

    def test_a_double_click_on_an_axis_label_switches_the_apps_units(self) -> None:
        plot = self.window.plot.getPlotItem()
        self.window.resize(760, 640)
        _pump(lambda: False, 0.1)

        def double_click(name: str) -> None:
            at = plot.getAxis(name).label.sceneBoundingRect().center()
            self.window._on_plot_clicked(mock.Mock(button=lambda: Qt.MouseButton.LeftButton, double=lambda: True, scenePos=lambda: at))

        double_click("left")  # no calibration yet: said, nothing changes
        self.assertIn("calibration", self.said[-1])
        self.assertEqual(plot.getAxis("left").labelText, "Position x, y, r (px)")
        before = np.array(self.window.curve_y.getData()[1])
        before_x = np.array(self.window.curve_x.getData()[1])
        np.testing.assert_allclose(self.window.curve_r.getData()[1], np.hypot(before_x, before))  # the total shift
        self.m.geometry.set_measurement_anchors(0.0, 0.0, 100.0, 0.0)
        self.m.geometry.apply_measurement_calibration(250.0, 0.0)  # 2.5 um per px on both axes; calibrating switches the app to um
        self.assertEqual(plot.getAxis("left").labelText, "Position x, y, r (µm)")
        np.testing.assert_allclose(self.window.curve_y.getData()[1], 2.5 * before)
        np.testing.assert_allclose(self.window.curve_r.getData()[1], np.hypot(self.window.curve_x.getData()[1], 2.5 * before))
        double_click("left")
        self.assertEqual(self.m.geometry.settings().display_units, "px")
        self.assertEqual(plot.getAxis("left").labelText, "Position x, y, r (px)")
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

    def test_copy_and_save_give_the_report(self) -> None:
        self.window.copy_button.click()
        self.assertIn("Position check", QGuiApplication.clipboard().text())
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
        self.assertEqual(self.ui_state.get(POSITION_WINDOW_SIZE), [900, 700])
        self.assertEqual(self.ui_state.get(POSITION_WINDOW_VIEW), "steps")


class DensityTests(PositionAppBase):
    """One frame in every N, in recording order (2026-12-06). The test dataset has no frame times: recording order is cube, then wavelength."""

    def _spin(self, menu):
        return menu.findChild(QtWidgets.QSpinBox, "position_density")

    def test_the_default_is_one_in_five_held_to_one_frame_per_cube(self) -> None:
        row = PositionGroup()
        try:
            self.assertEqual(row.density(), 5)
            self.assertIn("one frame in every 5", row.position_button.toolTip())
        finally:
            row.deleteLater()
        self.load()
        self.assertEqual(self.position.max_every(), len(made.WAVELENGTHS))
        sampling = self.position.sampling(5)
        self.assertEqual(sampling.every, len(made.WAVELENGTHS))  # held: every cube keeps one frame
        self.assertEqual({c for c, _w in sampling.frames}, set(made.CUBES))

    def test_a_click_measures_one_frame_in_every_n_staggered_across_cubes(self) -> None:
        self.load()
        self.row.set_density(2)
        started: list[str] = []
        self.position.started.connect(started.append)
        self.row.position_button.click()
        self.assertEqual(started, ["position check, one frame in 2"])
        self.wait()
        self.assertEqual(self.done[-1][0], "completed", self.done[-1])
        ordered = [(c, float(w)) for c in made.CUBES for w in made.WAVELENGTHS]
        measured = sorted((r.cube_index, float(r.wavelength_nm)) for r in self.position.view().result.run.records)
        self.assertEqual(measured, sorted(ordered[::2]))
        self.assertEqual({c for c, _w in measured}, set(made.CUBES))  # 3 wavelengths, every 2nd frame: no cube left out
        self.assertEqual(self.position.stale_reason(), "")

    def test_the_menu_shows_what_n_measures_and_remembers_the_choice(self) -> None:
        self.load()
        self.position.seconds_per_frame = 2.0
        menu = self.row.position_menu()
        try:
            spin = self._spin(menu)
            info = menu.findChild(QtWidgets.QLabel, "position_density_info")
            self.assertEqual((spin.minimum(), spin.maximum(), spin.value()), (1, len(made.WAVELENGTHS), 1))
            total = len(made.CUBES) * len(made.WAVELENGTHS)
            self.assertEqual(info.text(), f"{total} of {total} frames, one every 0.1 s, about {2.0 * total:.0f} s")  # the test frames are 0.1 s apart
            spin.setValue(3)
            self.assertIn(f"{len(made.CUBES)} of {total} frames", info.text())
            self.assertEqual(self.row.density(), 3)
            self.assertEqual(self.ui_state.get(POSITION_EVERY.key), 3)
            self.assertIn("one frame in every 3", self.row.position_button.toolTip())
        finally:
            menu.deleteLater()

    def test_without_a_dataset_the_menu_says_so(self) -> None:
        menu = self.row.position_menu()
        try:
            self.assertIn("Open a dataset", menu.findChild(QtWidgets.QLabel, "position_density_info").text())
        finally:
            menu.deleteLater()

    def test_the_density_and_the_speed_are_restored_at_launch(self) -> None:
        state = UiStateStore({POSITION_EVERY.key: 4, POSITION_SECONDS_PER_FRAME.key: 0.5})
        row, host = PositionGroup(), QtWidgets.QMainWindow()
        try:
            presenter = app_rewrite._wire_position_check(host, self.m, row, state, self.sensorgram)
            self.assertEqual(row.density(), 4)
            self.assertEqual(self.position.seconds_per_frame, 0.5)
            presenter.window().close()
        finally:
            host.deleteLater()
            row.deleteLater()
            QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


class GridTests(PositionAppBase):
    """The correction grid (2026-12-07): offered in the menu, remembered, and an applied correction is rebuilt on it (undoable)."""

    def _choices(self, menu) -> list:
        grid = next(a.menu() for a in menu.actions() if a.text() == GRID_TEXT)
        return grid.actions()

    def test_the_menu_offers_three_steps_and_remembers_the_choice(self) -> None:
        menu = self.row.position_menu()
        try:
            choices = self._choices(menu)
            self.assertEqual([a.isChecked() for a in choices], [False, True, False])  # 0.02 / 0.05 (default) / 0.1
            choices[2].trigger()
        finally:
            menu.deleteLater()
        self.assertEqual(self.row.grid(), 0.1)
        self.assertEqual(self.ui_state.get(POSITION_GRID.key), 0.1)
        self.row.set_grid(0.07)  # a saved value that is not offered: the nearest step
        self.assertEqual(self.row.grid(), 0.05)

    def test_an_applied_correction_follows_the_grid_and_undo_brings_the_old_one_back(self) -> None:
        self.load()
        self.row.position_button.click()
        self.wait()
        self.assertEqual(self.done[-1][0], "completed", self.done[-1])
        self.row.apply_button.click()
        self.assertTrue(self.m.corrections.position_active())
        self.assertEqual(self.m.corrections.position_table().q_px, 0.05)
        menu = self.row.position_menu()
        try:
            self._choices(menu)[0].trigger()
        finally:
            menu.deleteLater()
        self.assertEqual(self.m.corrections.position_table().q_px, 0.02)
        undo_manager.undo()
        self.assertEqual(self.m.corrections.position_table().q_px, 0.05)

    def test_the_wand_is_one_undo_step(self) -> None:
        """Audit 2026-12-16 B8: the table and the switch were two steps; the second Ctrl+Z seemed to do nothing."""
        self.load()
        self.row.position_button.click()
        self.wait()
        self.row.apply_button.click()
        self.assertTrue(self.m.corrections.position_active())
        self.assertEqual(undo_manager.undo_label, "Position correction on/off")
        undo_manager.undo()
        self.assertFalse(self.m.corrections.position_enabled())
        self.assertIsNone(self.m.corrections.position_table())
        undo_manager.redo()
        self.assertTrue(self.m.corrections.position_active())

    def test_switched_off_the_grid_is_only_remembered(self) -> None:
        self.load()
        self.row.position_button.click()
        self.wait()
        self.row.set_grid(0.1)
        self.row.grid_changed.emit(0.1)
        self.assertIsNone(self.m.corrections.position_table())  # nothing applied: nothing built
        self.row.apply_button.click()
        self.assertEqual(self.m.corrections.position_table().q_px, 0.1)  # the wand builds on the chosen grid


class MenuTests(unittest.TestCase):
    def test_the_right_click_menu_offers_what_can_be_done_now(self) -> None:
        tab = PositionGroup()
        asked: list[object] = []
        tab.position_requested.connect(lambda: asked.append("run"))
        tab.position_show_requested.connect(lambda: asked.append("show"))
        try:
            menu = tab.position_menu()
            self.assertIsInstance(menu.actions()[0], QtWidgets.QWidgetAction)  # the density
            actions = [a for a in menu.actions() if not a.isSeparator() and not isinstance(a, QtWidgets.QWidgetAction)]
            self.assertEqual([a.text() for a in actions], [POSITION_RUN_TEXT, GRID_TEXT, POSITION_SHOW_TEXT])
            self.assertTrue(all(not a.icon().isNull() for a in actions))
            for action in actions:
                action.trigger()
            self.assertEqual(asked, ["run", "show"])
            menu.deleteLater()
            tab.set_position_running(True)
            running = tab.position_menu()
            self.assertEqual([a.text() for a in running.actions() if not a.isSeparator()], [POSITION_SHOW_TEXT])
            running.deleteLater()
        finally:
            tab.deleteLater()


if __name__ == "__main__":
    unittest.main()
