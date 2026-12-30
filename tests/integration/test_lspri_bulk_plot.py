"""The floating S_bulk plot (`panels/sensorgram/bulk_plot.py`, 2026-11-12): lines, filled points for the S_bulk set, hollow points for the other steps with an RI, the fitted
line with its legend, the notes, the export. A real `QApplication` in-process (offscreen); no dataset files."""

from __future__ import annotations

import math
import sys
import unittest

from PyQt6 import QtWidgets

_APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent
from tests._plot_windows import show_drawn

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    import numpy as np
    import pyqtgraph as pg

    from lspr_imaging_app.analysis.step_table import RowNumbers
    from lspr_imaging_app.panels.sensorgram.bulk_plot import BulkLine, BulkPlotWindow, PlotStep, lines_from_series
    from lspr_imaging_app.panels.sensorgram.plot_look import LINES_GROUPS
    from lspr_imaging_app.panels.sensorgram.view_settings import LEGEND_SHOW
    from lspr_imaging_app.panels.ui_state import UiStateStore
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

RI = (1.33300, 1.34531, 1.35762, 1.33500)
REFS = tuple(("m", i + 1, 1000 * i, f"s{i}") for i in range(4))
NAMES = ("H2O", "10perEG", "20perEG", "Protein")


def _steps(in_set=(True, True, True, False)):
    return [PlotStep(REFS[i], i + 1, NAMES[i], RI[i], math.nan, in_set[i]) for i in range(4)]


def _numbers(extra=0.8):
    means = [600.0 + 200.0 * (r - RI[0]) for r in RI]
    means[3] += extra  # the protein step shifts more than the bulk RI explains
    return RowNumbers(refs=REFS, n=np.full(4, 25), mean=np.array(means), sd=np.full(4, 0.05))


class BulkPlotWindowTest(unittest.TestCase):
    def setUp(self) -> None:
        self.window = BulkPlotWindow()

    def tearDown(self) -> None:
        self.window.close()
        self.window.deleteLater()

    def _items(self, kind):
        return [i for i in self.window._plot.getPlotItem().items if isinstance(i, kind)]

    def test_points_line_band_and_legend(self) -> None:
        w = self.window
        w.set_steps(_steps(), 589.3)
        w.set_lines([BulkLine("ROI 1", "#4e79a7", _numbers())], y_label="Peak position (nm)")
        show_drawn(w)
        scatters = self._items(pg.ScatterPlotItem)
        self.assertEqual(sorted(len(s.data) for s in scatters), [1, 3])  # 3 filled (in the set), 1 hollow (the protein)
        names = [label.text for _sample, label in w._legend.items]  # the legend's entries (their samples are not items of the plot)
        self.assertEqual(len(names), 1)
        self.assertIn("S_bulk = 200.0", names[0])
        self.assertIn("nm/RIU", names[0])
        self.assertEqual(len(self._items(pg.PlotCurveItem)), 1)  # the fitted line

        bands = self._items(pg.FillBetweenItem)
        self.assertEqual(len(bands), 1)  # the line's uncertainty band ...
        band = bands[0].path().boundingRect()
        self.assertFalse(bands[0].path().isEmpty())  # ... with a real shape (it was empty, i.e. not drawn, when its curves were PlotDataItem(pen=None))
        self.assertAlmostEqual(band.left(), min(RI), places=6)
        self.assertAlmostEqual(band.right(), max(RI), places=6)
        self.assertIn("589.3 nm", w._plot.getPlotItem().getAxis("bottom").labelText)
        self.assertTrue(w._plot.getPlotItem().getAxis("bottom").labelText.startswith("Refractive index"))
        self.assertEqual(w.windowTitle(), "Bulk sensitivity")
        x_lo, x_hi = w._plot.getPlotItem().vb.viewRange()[0]  # the x axis spans the lowest to the highest RI (plus a little room), not more
        self.assertLess(x_lo, min(RI))
        self.assertGreater(x_lo, min(RI) - 0.1 * (max(RI) - min(RI)))
        self.assertGreater(x_hi, max(RI))
        self.assertLess(x_hi, max(RI) + 0.1 * (max(RI) - min(RI)))
        self.assertEqual(w.status.text(), "")
        vb = w._plot.getPlotItem().vb
        vb.enableAutoRange()
        vb.autoRange()  # the "A" button (View All): x must stay around the RIs, not run down to 0 (an empty band path did that)
        self.assertGreater(vb.viewRange()[0][0], 1.0)
        self.assertLess(vb.viewRange()[0][1], 1.5)

    def test_every_line_is_drawn_there_is_no_cap(self) -> None:
        """Until 2026-12-19 only the first 12 lines were drawn (and the rest named in the status line)."""
        w = self.window
        w.set_steps(_steps(), 589.3)
        w.set_lines([BulkLine(f"ROI {i}", "#4e79a7", _numbers(0.1 * i)) for i in range(30)], y_label="Peak position (nm)")
        show_drawn(w)
        self.assertEqual(len(self._items(pg.FillBetweenItem)), 30)
        self.assertEqual(w.status.text(), "")
        # The legend follows the Legend menu as the Sensorgram's does: Auto names no line past MAX_LEGEND_ENTRIES (24), Show names every one.
        self.assertEqual(len(w._legend.items), 0)
        w.look._mode_buttons[LEGEND_SHOW].click()
        _APP.processEvents()
        self.assertEqual(len(w._legend.items), 30)

    def test_point_size_control_redraws_and_is_remembered(self) -> None:
        store = UiStateStore({})
        w = self.window
        w.restore_ui_state(store)
        w.set_steps(_steps(), None)
        w.set_lines([BulkLine("ROI 1", "#4e79a7", _numbers())], y_label="Peak position (nm)")
        show_drawn(w)

        def sizes() -> set[float]:
            return {float(s.opts["size"]) for s in self._items(pg.ScatterPlotItem)}  # (per point it is -1 = "the item's size")

        self.assertEqual(sizes(), {9.0, 10.0})  # the window's own default; the steps outside the set one larger
        w.look.point_size.setValue(12)  # the Points & lines menu (the one definition every plot uses)
        self.assertEqual(sizes(), {12.0, 13.0})
        self.assertEqual(store.get("sensorgram/bulk_plot_look_point_size"), 12)
        other = BulkPlotWindow()  # a later start-up: the saved size comes back
        try:
            other.restore_ui_state(store)
            self.assertEqual(other.look.point_size.value(), 12)
        finally:
            other.close()
            other.deleteLater()

    def test_ri_std_is_drawn_as_horizontal_bars_and_named_in_the_tip(self) -> None:
        w = self.window
        steps = [PlotStep(s.ref, s.order, s.name, s.ri, 0.002 if s.order != 2 else math.nan, s.in_set) for s in _steps()]  # step 2 has an RI but no Std
        w.set_steps(steps, 589.3)
        w.set_lines([BulkLine("ROI 1", "#4e79a7", _numbers())], y_label="Peak position (nm)")
        show_drawn(w)
        bars = self._items(pg.ErrorBarItem)
        widths = sorted(float(v) for bar in bars for v in np.atleast_1d(bar.opts["width"]))
        self.assertEqual(widths, [0.0, 0.004, 0.004, 0.004])  # 2 x Std (the bars are centred: total width), none where the RI has no Std
        tips = [tip for s in self._items(pg.ScatterPlotItem) for tip in s.data["data"]]
        self.assertTrue(any("at RI 1.33300 ± 0.00200" in tip for tip in tips))
        self.assertTrue(any(tip.endswith("at RI 1.34531") for tip in tips))  # no Std: no ±

    def test_too_few_steps_in_the_set_says_so_and_draws_no_line(self) -> None:
        w = self.window
        w.set_steps(_steps((True, False, False, False)), None)
        w.set_lines([BulkLine("ROI 1", "#4e79a7", _numbers())], y_label="Peak position (nm)")
        show_drawn(w)
        self.assertIn("at least two steps", w.status.text())
        self.assertFalse([i for i in self._items(pg.PlotDataItem) if i.name()])

    def test_export_has_every_point_with_its_excess_and_the_fit(self) -> None:
        w = self.window
        w.set_steps(_steps(), 589.3)
        w.set_lines([BulkLine("ROI 1", "#4e79a7", _numbers(extra=0.8))], y_label="Peak position (nm)")
        show_drawn(w)
        data = w.export_data()
        points = data.tables["s_bulk_points"]
        protein = next(row for row in points.rows if row[2] == "Protein")
        excess = protein[points.header.index("measured_minus_predicted")]
        self.assertAlmostEqual(excess, 0.8, places=6)
        fits = data.tables["s_bulk_fits"]
        self.assertAlmostEqual(fits.rows[0][fits.header.index("s_bulk")], 200.0, places=6)

    def test_groups_mode_asks_for_a_calculation_and_the_choice_is_remembered(self) -> None:
        store = UiStateStore({})
        w = self.window
        w.restore_ui_state(store)
        asked = []
        w.calculate_requested.connect(lambda: asked.append(1))
        w.set_lines_mode(LINES_GROUPS)
        self.assertEqual(store.get("sensorgram/bulk_plot_lines"), LINES_GROUPS)
        w.set_steps(_steps(), None)
        w.set_lines([], y_label="Shift (nm)", note="2 groups not calculated yet.", need_calculation=True)
        show_drawn(w)
        self.assertFalse(w.calculate_button.isHidden())
        w.calculate_button.click()
        self.assertEqual(asked, [1])
        self.assertIn("not calculated", w.status.text())

    def test_closing_the_window_says_so(self) -> None:
        closed = []
        self.window.closed.connect(lambda: closed.append(1))
        self.window.show()
        self.window.close()
        self.assertEqual(closed, [1])


class LinesFromSeriesTest(unittest.TestCase):
    def test_a_line_without_step_numbers_is_left_out(self) -> None:
        from types import SimpleNamespace

        from lspr_imaging_app.analysis.step_stats import LineStepValues

        keys = tuple((ref, 1000 * i, 1000 * i + 900) for i, ref in enumerate(REFS))  # `EffectiveStep.extent_key`s
        values = LineStepValues(n=np.full(4, 10), mean=np.arange(4.0), sd=np.full(4, 0.1), between_rois=False, step_keys=keys)
        series = [SimpleNamespace(label="ROI 1", color="#ff0000", step_values=values), SimpleNamespace(label="ROI 2", color="#00ff00", step_values=None)]
        lines = lines_from_series(series, keys)
        self.assertEqual([line.label for line in lines], ["ROI 1"])
        self.assertEqual(lines[0].numbers.refs, REFS)

    def test_numbers_are_found_by_step_never_by_position(self) -> None:
        """2026-12-17 audit B2: after a step was removed or moved, and before the Sensorgram computed again, a line must not hand one step another step's numbers."""
        from types import SimpleNamespace

        from lspr_imaging_app.analysis.step_stats import LineStepValues

        keys = tuple((ref, 1000 * i, 1000 * i + 900) for i, ref in enumerate(REFS))
        values = LineStepValues(n=np.full(4, 10), mean=np.arange(4.0), sd=np.full(4, 0.1), between_rois=False, step_keys=keys)
        series = [SimpleNamespace(label="ROI 1", color="#ff0000", step_values=values)]
        removed = lines_from_series(series, keys[1:])  # step 1 removed: the others keep their own numbers
        np.testing.assert_array_equal(removed[0].numbers.mean, [1.0, 2.0, 3.0])
        moved = (keys[0], (keys[1][0], 1000, 1500), keys[2], keys[3])  # step 2's end was moved: its old number is not fitted
        numbers = lines_from_series(series, moved)[0].numbers
        self.assertTrue(np.isnan(numbers.mean[1]) and numbers.n[1] == 0)
        np.testing.assert_array_equal(numbers.mean[[0, 2, 3]], [0.0, 2.0, 3.0])
        self.assertEqual(lines_from_series(series, ((("a", 99), 0, 1),)), [])  # a step it was not computed for: no line


if __name__ == "__main__":
    unittest.main()
