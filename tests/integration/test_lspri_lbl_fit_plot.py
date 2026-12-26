"""The LbL plot window's Fitting menu (`panels/sensorgram/lbl_fit_controls.py`) and fitted curves (`lbl_plot.py`): the menu shows and writes the session's fit options
(one undo step each; options that cannot be used are said in red and not applied), the curves are drawn for ROI lines only, and the fits run while the window shows
them. A fake stands in for the fit module (what the window reads); the fits themselves are real (`analysis/lbl_fit.fit_lbl`)."""

from __future__ import annotations

import math
import sys
import unittest

from PyQt6 import QtWidgets
from PyQt6.QtCore import QObject, Qt, pyqtSignal

_APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    import numpy as np
    import pyqtgraph as pg

    from lspr_imaging_app.analysis.lbl_fit import END_ALL, END_FALLS, LblFitOptions, fit_lbl
    from lspr_imaging_app.analysis.step_table import RowNumbers
    from lspr_imaging_app.panels.sensorgram.bulk_plot import BulkLine
    from lspr_imaging_app.panels.sensorgram.lbl_fit_controls import CURVES_KEY, LblFitControls, summary_text
    from lspr_imaging_app.panels.sensorgram.lbl_plot import SHIFT_CYCLE, LblPlotWindow, LblStep
    from lspr_imaging_app.panels.ui_state import UiStateStore
    from lspr_imaging_app.selection.lbl_fit_module import FitSummary, LblFitSettings
    from lspr_imaging_app.undo import undo_manager
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

CYCLES = 12
REFS = tuple(("m", k) for k in range(CYCLES))


def _numbers(a: float = 6.0, tau: float = 3.0) -> RowNumbers:
    n = np.arange(CYCLES, dtype=float) - 2
    mean = 700.0 + np.where(n >= 0, a * (1 - np.exp(-n / tau)), 0.0) + 0.01 * np.sin(np.arange(CYCLES))
    return RowNumbers(refs=REFS, n=np.full(CYCLES, 25), mean=mean, sd=np.full(CYCLES, 0.1))


class _Fits(QObject):
    """What the window reads of `LblFitModule`."""

    fits_changed = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self._settings = LblFitSettings(self)
        self.fits = {}
        self.active: dict[str, bool] = {}

    def settings(self):
        return self._settings

    def summary(self):
        return FitSummary(len(self.fits), 0, {}, 1.0, False)

    def roi_fit(self, roi_id):
        fit = self.fits.get(roi_id)
        return None if fit is None else (fit, True)

    def set_active(self, active: bool, who: str = "table") -> None:
        self.active[who] = active

    def record(self):
        return {"options": "the module's record"}


def _dashed_curves(window) -> list:
    return [i for i in window._plot.getPlotItem().items if isinstance(i, pg.PlotCurveItem) and i.opts["pen"].style() == Qt.PenStyle.DashLine]


class FittingMenuTest(unittest.TestCase):
    def setUp(self) -> None:
        undo_manager.clear()
        self.parent = QtWidgets.QWidget()
        self.settings = LblFitSettings()
        self.controls = LblFitControls(self.parent, self.settings, lambda: None)

    def tearDown(self) -> None:
        self.parent.deleteLater()
        undo_manager.clear()

    def test_the_fields_show_the_options_and_write_them_back_as_one_undo_step(self) -> None:
        self.assertEqual(self.controls.start_cycle.value(), 3)
        self.assertEqual(self.controls.a_max.text(), "")  # no upper limit
        self.assertFalse(self.controls.reset_button.isEnabled())
        self.controls.start_cycle.setValue(4)
        self.assertEqual(self.settings.options().start_cycle, 4)
        self.controls.end_buttons[END_ALL].click()
        self.assertEqual(self.settings.options().end_rule, END_ALL)
        self.assertFalse(self.controls.falls_in_row.isEnabled())  # means nothing without "Falls in a row"
        undo_manager.undo()
        self.assertEqual(self.settings.options().end_rule, END_FALLS)
        self.assertTrue(self.controls.end_buttons[END_FALLS].isChecked())  # the panel follows an undo
        undo_manager.undo()
        self.assertEqual(self.controls.start_cycle.value(), 3)
        undo_manager.redo()
        self.assertEqual(self.settings.options().start_cycle, 4)

    def test_options_that_cannot_be_used_are_said_in_red_and_not_applied(self) -> None:
        self.controls.tau_min.setText("abc")
        self.controls.tau_min.editingFinished.emit()
        self.assertIn("τ minimum", self.controls.problem())
        self.assertIn("Not applied", self.controls.note.text())
        self.assertEqual(self.settings.options(), LblFitOptions())
        self.controls.tau_min.setText("200")  # above the maximum
        self.controls.tau_min.editingFinished.emit()
        self.assertIn("decay limits", self.controls.problem())
        self.assertEqual(self.settings.options(), LblFitOptions())
        self.controls.tau_min.setText("0.5")
        self.controls.tau_min.editingFinished.emit()
        self.assertEqual(self.controls.problem(), "")
        self.assertEqual(self.settings.options().tau_min, 0.5)

    def test_blank_fields_mean_no_limit_and_reset_puts_the_defaults_back(self) -> None:
        self.controls.a_max.setText("20")
        self.controls.a_max.editingFinished.emit()
        self.controls.last_cycle.setText("9")
        self.controls.last_cycle.editingFinished.emit()
        self.assertEqual((self.settings.options().a_max, self.settings.options().last_cycle), (20.0, 9))
        self.controls.a_max.setText("")
        self.controls.a_max.editingFinished.emit()
        self.assertTrue(math.isinf(self.settings.options().a_max))
        self.assertTrue(self.controls.reset_button.isEnabled())
        self.controls.reset_button.click()
        self.assertEqual(self.settings.options(), LblFitOptions())
        self.assertEqual(self.controls.last_cycle.text(), "")

    def test_summary_line(self) -> None:
        self.assertIn("No fits yet", summary_text(FitSummary(0, 0, {}, math.nan, False)))
        text = summary_text(FitSummary(200, 3, {"poor fit": 20, "not levelled off": 5}, 4.15, False))
        self.assertIn("S0 for 200 ROIs", text)
        self.assertIn("none for 3", text)
        self.assertIn("10.0 % poor fit", text)
        self.assertIn("2.5 % not levelled off", text)


class FittedCurvesTest(unittest.TestCase):
    def setUp(self) -> None:
        undo_manager.clear()
        self.fits = _Fits()
        self.window = LblPlotWindow(None, fits=self.fits)
        self.window.set_steps([LblStep(REFS[k], k + 1, "H2O") for k in range(CYCLES)])
        self.roi = BulkLine("ROI 7", "#38bdf8", _numbers(), roi_id=7)
        self.group = BulkLine("Group A (n=3)", "#f59e0b", _numbers(5.0, 4.0), short_label="Group A")
        numbers = self.roi.numbers
        self.fit = fit_lbl(numbers.mean, numbers.sd / 5.0, LblFitOptions(end_rule=END_ALL))
        self.fits.fits[7] = self.fit
        self.window.set_lines([self.roi, self.group], y_label="Δλ (nm)")
        self.window.show()

    def tearDown(self) -> None:
        self.window.close()
        self.window.deleteLater()
        undo_manager.clear()

    def test_curves_only_when_asked_and_only_for_roi_lines(self) -> None:
        self.assertEqual(_dashed_curves(self.window), [])
        self.assertFalse(self.fits.active.get("plot", False))
        self.window.fitting.curves.click()
        self.assertTrue(self.fits.active["plot"])  # the fits run while the window shows them
        curves = _dashed_curves(self.window)
        self.assertEqual(len(curves), 1)  # the ROI line; the group has none of its own
        x, y = curves[0].getData()
        self.assertEqual((x[0], x[-1]), (self.fit.origin_cycle, self.fit.end_cycle))
        expected = self.fit.curve(x) - self.roi.numbers.mean[0]
        np.testing.assert_allclose(y, expected, rtol=0, atol=1e-12)
        self.assertIn("1 ROI line", self.window.status.text())
        self.window.close()
        self.assertFalse(self.fits.active["plot"])

    def test_per_cycle_view_draws_the_models_change_from_the_cycle_before(self) -> None:
        self.window.fitting.curves.click()
        self.window.set_shift_mode(SHIFT_CYCLE)
        x, y = _dashed_curves(self.window)[0].getData()
        self.assertEqual(x[0], self.fit.origin_cycle + 1)
        np.testing.assert_allclose(y, self.fit.curve(x) - self.fit.curve(x - 1.0), rtol=0, atol=1e-12)

    def test_group_lines_say_why_there_is_no_curve_and_the_export_has_the_fits(self) -> None:
        self.window.fitting.curves.click()
        data = self.window.export_data()
        rows = data.tables["lbl_fits"].rows
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][1], 7)
        self.assertAlmostEqual(rows[0][2], self.fit.s0, places=12)
        self.assertIn("lbl_fit", data.info)
        self.window.set_lines([self.group], y_label="Δλ (nm)")
        self.assertIn("ROI lines only", self.window.status.text())

    def test_the_toggle_is_remembered(self) -> None:
        store = UiStateStore()
        self.window.restore_ui_state(store)
        self.window.fitting.curves.click()
        self.assertIs(store.get(CURVES_KEY), True)
        again = LblPlotWindow(None, fits=self.fits)
        again.restore_ui_state(store)
        self.assertTrue(again.fitting.curves_shown())
        again.deleteLater()


if __name__ == "__main__":
    unittest.main()
