"""The column plot of the ROI / Groups table (2026-12-03): the selected columns as points / lines or a histogram, in a floating window.

Pinned: the numbers are the table's, in the table's order; the window follows the column selection (also when the Sensorgram's plan bar changes it) and the ROI selection;
Rows Selected / All / Groups; one panel per quantity; a click on a point or bar selects its ROIs (Ctrl toggles); a blank cell is left out and counted; a closed window reads
nothing; a hidden table is brought up to date before it is read, and during a drag the plot waits; export headers are ASCII; the plot's axis options are session values.
"""

from __future__ import annotations

import sys
import unittest
from unittest import mock

import numpy as np
import pyqtgraph as pg
from PyQt6 import QtWidgets
from PyQt6.QtCore import Qt

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

_APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

try:
    from lspr_imaging_app.panels.roi_table import column_plot_data as data
    from lspr_imaging_app.panels.roi_table import column_plot_window as plot_window
    from lspr_imaging_app.panels.roi_table.column_keys import column_key
    from lspr_imaging_app.panels.roi_table.column_plot_link import wire_column_plot
    from lspr_imaging_app.panels.roi_table.rows import COLUMN_COUNT, COLUMN_NAME, COLUMN_SAMPLE, COLUMN_X
    from lspr_imaging_app.panels.roi_table.step_columns import sort_value
    from lspr_imaging_app.panels.super_highlight import SUPER_HIGHLIGHT_COLOR
    from lspr_imaging_app.selection.plot_axes_module import PLOT_COLUMNS
    from lspr_imaging_app.domain.plot_axes import AxisOptions, PlotAxes
    from tests.integration.test_lspri_plan_bar import _pump
    from tests.integration.test_lspri_step_column_width import WidthBase
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

CTRL, NONE = Qt.KeyboardModifier.ControlModifier, Qt.KeyboardModifier.NoModifier


class _Click:
    def __init__(self, modifiers=NONE) -> None:
        self._modifiers = modifiers
        self.accepted = False

    def modifiers(self):
        return self._modifiers

    def accept(self) -> None:
        self.accepted = True


def _table(*columns: tuple[str, list[float]], groups: tuple[str, ...]) -> data.PlotTable:
    rows = tuple(
        data.PlotRow(f"ROI {i}", str(i), (i,), "#111111", name, "#222222" if name else "", selected=False) for i, name in enumerate(groups, start=1)
    )
    made = []
    for title, values in columns:
        y = np.array(values, dtype=np.float64)
        nothing = np.full(y.size, np.nan)
        made.append(data.PlotColumn((title,), title, "Shift (nm)", "", data.ERROR_NONE, y, nothing, nothing, nothing, np.ones(y.size, dtype=bool), title))
    return data.PlotTable(data.ROWS_ALL, rows, tuple(made))


class ColumnPlotDataTest(unittest.TestCase):
    def test_the_bins_of_the_values_are_the_ones_numpy_counts(self) -> None:
        values = np.random.default_rng(1).normal(2.0, 0.4, 165)
        values[[3, 40]] = np.nan
        edges = data.bin_edges(values)
        self.assertTrue(data.AUTO_BIN_LIMITS[0] <= len(edges) - 1 <= data.AUTO_BIN_LIMITS[1])
        index = data.bin_index(values, edges)
        self.assertEqual(list(index[[3, 40]]), [-1, -1])
        np.testing.assert_array_equal(np.bincount(index[index >= 0], minlength=len(edges) - 1), np.histogram(values[np.isfinite(values)], edges)[0])
        self.assertEqual(len(data.bin_edges(values, 7)), 8)

    def test_equal_values_and_no_values(self) -> None:
        edges = data.bin_edges(np.array([3.0, 3.0, 3.0]))
        self.assertTrue(edges[0] < 3.0 < edges[-1])
        self.assertIsNone(data.bin_edges(np.array([np.nan])))

    def test_coloured_by_group_a_column_is_one_series_per_group_and_an_empty_one_is_left_out(self) -> None:
        table = _table(("a", [1.0, 2.0, np.nan]), ("b", [4.0, 5.0, 6.0]), groups=("G", "G", ""))
        series = data.series_of(table, [0, 1], data.COLOUR_GROUPS, split_groups=True)
        self.assertEqual([(s.column, s.rows, s.label, s.count) for s in series], [(0, (0, 1), "a · G", 2), (1, (0, 1), "b · G", 2), (1, (2,), "b · no group", 1)])
        by_column = data.series_of(table, [0, 1], data.COLOUR_COLUMNS, split_groups=True)
        self.assertEqual([(s.column, s.rows, s.count) for s in by_column], [(0, (0, 1, 2), 2), (1, (0, 1, 2), 3)])
        self.assertNotEqual(by_column[0].color, by_column[1].color)

    def test_the_summary_leaves_missing_values_out(self) -> None:
        n, mean, median, sd = data.summary(np.array([1.0, np.nan, 3.0]))
        self.assertEqual(n, 2)
        self.assertAlmostEqual(mean, 2.0)
        self.assertAlmostEqual(median, 2.0)
        self.assertAlmostEqual(sd, np.sqrt(2.0))


class ColumnPlotWindowTest(WidthBase):
    def setUp(self) -> None:
        super().setUp()
        self.plot = wire_column_plot(None, self.view, self.m.selection, self.table, self.m.line_order, self.m.plot_axes, self.ui, (lambda: (None, {}),))
        self.link = self.plot.link
        self.button = self.view.column_plot_source.button
        self.roi_ids = sorted(r.area_roi_id for r in self.m.roi_toolbox.rois())
        self.step = self.model.step_columns()[0]
        self.step_number = COLUMN_COUNT

    def tearDown(self) -> None:
        self.plot.close()
        self.plot.deleteLater()
        super().tearDown()

    def open_with(self, *columns: int, rows: str = data.ROWS_ALL) -> None:
        self.button.setChecked(True)
        self.plot._row_buttons[rows].click()
        for i, column in enumerate(columns):
            self.tree.column_selection.click(column, NONE if i == 0 else CTRL)
        self.settle()

    def settle(self) -> None:
        _APP.processEvents()
        self.assertTrue(_pump(lambda: not self.link._timer.isActive() and not self.table.is_running()))
        _APP.processEvents()

    def scatters(self, panel=None) -> list:
        panel = panel or self.plot.panels()[0]
        return [i for i in panel.plot.getPlotItem().items if isinstance(i, pg.ScatterPlotItem)]

    def test_the_button_opens_the_window_and_it_says_what_to_do_without_a_column(self) -> None:
        self.button.click()
        self.settle()
        self.assertTrue(self.plot.isVisible())
        self.assertEqual(self.plot.panels(), [])
        self.assertEqual(self.plot.hint.text(), plot_window.HINT_NO_COLUMN)
        self.plot.close()
        self.assertFalse(self.button.isChecked())

    def test_rows_selected_follows_the_roi_selection(self) -> None:
        self.open_with(self.step_number, rows=data.ROWS_SELECTED)
        self.assertEqual(self.plot.hint.text(), plot_window.HINT_NO_SELECTION)
        self.m.selection.set_roi_selection({self.roi_ids[1]})
        self.settle()
        self.assertEqual([r.members for r in self.plot.table().rows], [(self.roi_ids[1],)])
        self.m.selection.set_roi_selection(set(self.roi_ids))
        self.settle()
        self.assertEqual(len(self.plot.table().rows), len(self.roi_ids))

    def test_the_numbers_and_the_order_are_the_tables(self) -> None:
        self.open_with(self.step_number)
        table = self.plot.table()
        listed = list(dict.fromkeys(r.roi_id for _group, rows in self.model.display_order() for r in rows))
        self.assertEqual([r.members[0] for r in table.rows], listed)
        mode = self.model.column_mode(self.step)
        expected = [sort_value(self.table.roi_cell(i, self.step.ref), mode) for i in listed]
        np.testing.assert_allclose(table.columns[0].y, [np.nan if v is None else v for v in expected])
        self.assertEqual(len(self.plot.panels()), 1)

    def test_it_follows_the_columns_also_when_the_plan_bar_selects_them(self) -> None:
        self.open_with(COLUMN_X)
        self.assertEqual([c.key for c in self.plot.table().columns], [COLUMN_X])
        self.tree.column_selection.set_step_keys([self.step.ref])  # what the Sensorgram's plan bar does: no `changed`
        self.settle()
        self.assertEqual([c.key for c in self.plot.table().columns], [COLUMN_X, column_key(self.step)])

    def test_different_quantities_get_a_panel_each_and_text_columns_are_said(self) -> None:
        self.open_with(COLUMN_NAME, COLUMN_X, COLUMN_SAMPLE, self.step_number)
        self.assertEqual(len(self.plot.panels()), 3)
        self.assertIn("no number to plot", self.plot.status.text())

    def test_all_rows_ring_the_selected_ones_and_a_click_selects(self) -> None:
        self.m.selection.set_roi_selection({self.roi_ids[0]})
        self.open_with(COLUMN_X)
        rings = [s for s in self.scatters() if s.opts["pen"].color().name() == SUPER_HIGHLIGHT_COLOR]
        self.assertEqual(sum(len(s.points()) for s in rings), 1)
        points = [p for s in self.scatters() if s not in rings for p in s.points()]
        other = next(p for p in points if p.data().members == (self.roi_ids[1],))
        scatter = self.scatters()[0]
        scatter.sigClicked.emit(scatter, [other], _Click())
        self.assertEqual(set(self.m.selection.selected_roi_ids()), {self.roi_ids[1]})
        first = next(p for p in points if p.data().members == (self.roi_ids[0],))
        scatter.sigClicked.emit(scatter, [first], _Click(CTRL))
        self.assertEqual(set(self.m.selection.selected_roi_ids()), {self.roi_ids[0], self.roi_ids[1]})
        scatter.sigClicked.emit(scatter, [first], _Click(CTRL))
        self.assertEqual(set(self.m.selection.selected_roi_ids()), {self.roi_ids[1]})

    def test_group_rows_hold_the_group_numbers(self) -> None:
        self.open_with(self.step_number, rows=data.ROWS_GROUPS)
        table = self.plot.table()
        self.assertIn("Pair", [r.label for r in table.rows])
        row = [r.label for r in table.rows].index("Pair")
        cell = self.table.group_cell(self.group_id, table.rows[row].members, self.step.ref)
        expected = None if cell is None else sort_value(cell, self.model.column_mode(self.step))
        np.testing.assert_allclose(table.columns[0].y[row], np.nan if expected is None else expected)

    def test_a_histogram_counts_every_value_once_and_a_bar_click_selects_its_rois(self) -> None:
        self.open_with(COLUMN_X)
        self.plot._type_buttons[plot_window.TYPE_HISTOGRAM].click()
        self.settle()
        panel = self.plot.panels()[0]
        self.assertEqual(sorted(m for bar in panel.bars for m in bar.members), self.roi_ids)
        self.assertFalse(self.plot.uncertainty.menu.isVisible())
        self.assertFalse(panel.bins_field.isHidden())  # a row of the panel's Axes menu
        self.assertFalse(panel.title.isHidden())
        self.plot._type_buttons[plot_window.TYPE_POINTS].click()
        self.assertTrue(panel.bins_field.isHidden())
        self.assertTrue(panel.title.isHidden())
        self.plot._type_buttons[plot_window.TYPE_HISTOGRAM].click()
        self.settle()
        bar = panel.bars[0]
        self.assertEqual(panel.members_at((bar.x0 + bar.x1) / 2.0, (bar.y0 + bar.y1) / 2.0), bar.members)
        self.assertEqual(panel.members_at(bar.x0 - 1e6, 0.5), ())

    def test_a_blank_cell_is_left_out_and_counted(self) -> None:
        self.open_with(COLUMN_SAMPLE, rows=data.ROWS_GROUPS)  # a group has no diameter of its own
        self.assertIn("missing", self.plot.status.text())
        self.assertTrue(np.isnan(self.plot.table().columns[0].y).all())

    def test_a_closed_window_reads_nothing(self) -> None:
        self.open_with(COLUMN_X)
        self.plot.close()
        before = self.plot.table()
        self.m.selection.set_roi_selection({self.roi_ids[0]})
        _APP.processEvents()
        self.assertFalse(self.link._timer.isActive())
        self.assertIs(self.plot.table(), before)

    def test_a_hidden_table_is_brought_up_to_date_and_a_drag_is_waited_for(self) -> None:
        self.open_with(COLUMN_X)
        self.view.set_panel_visible(False)
        added = self.m.roi_toolbox.add_roi(20.0, 20.0, sample_diameter_px=6.0)
        new_id = getattr(added, "area_roi_id", added)
        self.assertTrue(_pump(lambda: any(new_id in r.members for r in self.plot.table().rows)))
        self.view.set_panel_visible(True)
        self.view.set_edit_running(True)
        self.assertIsNone(self.view.column_plot_source.read())
        self.view.set_edit_running(False)
        self.assertIsNotNone(self.view.column_plot_source.read())

    def test_the_export_holds_the_rows_with_ascii_headers(self) -> None:
        self.open_with(COLUMN_X, self.step_number)
        for panel in self.plot.panels():
            exported = panel.export_data().tables["column_values"]
            self.assertEqual(len(exported.rows), len(self.roi_ids))
            self.assertTrue(all(h.isascii() for h in exported.header), exported.header)
        self.plot._type_buttons[plot_window.TYPE_HISTOGRAM].click()
        self.settle()
        bins = self.plot.panels()[0].export_data().tables["histogram_bins"]
        self.assertEqual(sum(row[3] for row in bins.rows), len(self.roi_ids))

    def test_the_axis_options_are_a_session_value_of_this_plot(self) -> None:
        self.open_with(COLUMN_X)
        panel = self.plot.panels()[0]
        labels = panel._labels
        self.m.plot_axes.set_axes(PLOT_COLUMNS, *labels, PlotAxes(AxisOptions(), AxisOptions(low=-100.0, high=500.0)))
        _APP.processEvents()
        self.assertIn(PLOT_COLUMNS, self.m.plot_axes.state())
        low, high = panel.plot.getPlotItem().getViewBox().viewRange()[1]
        self.assertAlmostEqual(low, -100.0, places=6)
        self.assertAlmostEqual(high, 500.0, places=6)

    def test_the_options_are_remembered(self) -> None:
        self.open_with(COLUMN_X)
        self.plot._type_buttons[plot_window.TYPE_HISTOGRAM].click()
        self.plot._colour_buttons[data.COLOUR_COLUMNS].click()
        panel = self.plot.panels()[0]
        panel.bins_field.setValue(9)
        again = plot_window.ColumnPlotWindow()
        again.restore_ui_state(self.ui)
        self.assertEqual((again.plot_type(), again.rows_mode(), again.colour_mode(), again.bins(panel.quantity)), (plot_window.TYPE_HISTOGRAM, data.ROWS_ALL, data.COLOUR_COLUMNS, 9))
        again.deleteLater()

    def test_the_bins_belong_to_a_quantity_and_the_axes_reset_puts_them_back(self) -> None:
        self.open_with(COLUMN_X, self.step_number)
        self.plot._type_buttons[plot_window.TYPE_HISTOGRAM].click()
        self.settle()
        first, second = self.plot.panels()
        first.bins_field.setValue(3)
        self.assertEqual((self.plot.bins(first.quantity), self.plot.bins(second.quantity)), (3, data.AUTO_BINS))
        histogram = first.export_data().tables["histogram_bins"]
        self.assertEqual(len(histogram.rows) % 3, 0)
        first.axes.reset()
        self.assertEqual((first.bins_field.value(), self.plot.bins(first.quantity)), (data.AUTO_BINS, data.AUTO_BINS))

    def test_the_window_has_one_row_of_controls_with_the_panels_icons_in_it(self) -> None:
        self.open_with(COLUMN_X)
        panel = self.plot.panels()[0]

        def middle(widget) -> int:
            return widget.mapTo(self.plot, widget.rect().center()).y()

        for button in (panel.axes.menu, panel.guides.menu, panel.export_button):
            self.assertTrue(button.isVisible())
            self.assertAlmostEqual(middle(button), middle(self.plot.plot_menu), delta=3)
        self.assertFalse(self.plot.pick_button.isVisible())  # one plot: nothing to pick
        self.assertTrue(panel.title.isHidden())
        self.assertIn("rows: All", self.plot.plot_menu.toolTip())

    def test_with_two_plots_the_rows_icons_are_the_picked_plots(self) -> None:
        self.open_with(COLUMN_X, self.step_number)
        first, second = self.plot.panels()
        self.assertTrue(self.plot.pick_button.isVisible())
        self.assertIn(first.quantity, self.plot.pick_button.text())
        self.assertEqual((first.axes.menu.isVisible(), second.axes.menu.isVisible()), (True, False))
        self.plot.pick_button.menu().actions()[1].trigger()
        self.assertIs(self.plot.picked_panel(), second)
        self.assertEqual((first.export_button.isVisible(), second.export_button.isVisible()), (False, True))
        first.plot.scene().sigMouseClicked.emit(mock.Mock())  # a click in a plot picks it
        self.assertIs(self.plot.picked_panel(), first)
        self.assertIn(first.quantity, self.plot.pick_button.text())
        self.plot.pick_panel(second.quantity)
        self.tree.column_selection.click(COLUMN_X, NONE)  # the picked quantity is gone: the first plot drawn
        self.settle()
        self.assertEqual([p.axes.menu.isVisible() for p in self.plot.panels()], [True])
        self.assertFalse(self.plot.pick_button.isVisible())


if __name__ == "__main__":
    unittest.main()
