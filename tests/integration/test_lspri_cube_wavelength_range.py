"""The cube / wavelength range (2026-12-04): the slider ribbon's "Range" section, what it does to the two sliders and Play, and the
export that follows it; also the OME-Zarr tab's "Skip excl." (the images marked Ignore are left out the same way).

A real Image panel over the 6-cube x 5-wavelength dataset of the slider-skip test (0 nm = the dark frame). One process per file.
Design: apps/LSPRi/eva/docs/range_2026-12-04.md.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QFileDialog, QMenu

from tests.integration import test_lspri_analysis_scan_row as rows
from tests.integration import test_lspri_slider_skip_panel as base
from tests._scan_in_process import scan_in_process
from lspr_imaging_app import app_rewrite
from lspr_imaging_app.app_wiring import analysis_scan as analysis_scan_wiring
from lspr_imaging_app.analysis import scan_store
from lspr_imaging_app.panels.image.analysis_tab import AnalysisTab
from lspr_imaging_app.panels.ui_state import UiStateStore
from lspr_imaging_app.storage.session_carry import ExportTransform
from lspr_imaging_app.dataset.io import load_image_array, load_ome_zarr_dataset
from lspr_imaging_app.dataset.ome_zarr_export import export_ome_zarr_dataset
from lspr_imaging_app.panels.image.export_tab import ExportTab
from lspr_imaging_app.panels.image.data_axis_slider import AxisWindow
from lspr_imaging_app.panels.image.range_controls import add_range_actions, padded_bounds
from lspr_imaging_app.selection.cube_display_module import MODE_TIME, parse_elapsed_seconds
from lspr_imaging_app.selection.frame_range import export_axes, index_limits


class FrameRangeTests(unittest.TestCase):
    def test_the_slider_limits_are_the_first_and_last_value_inside(self) -> None:
        values = [0.0, 500.0, 550.0, 600.0]
        self.assertEqual(index_limits(values, (480.0, 560.0)), (1, 2))
        self.assertIsNone(index_limits(values, None))
        self.assertIsNone(index_limits(values, (0.0, 900.0)))  # everything
        self.assertIsNone(index_limits(values, (700.0, 800.0)))  # nothing: never an empty slider

    def test_the_export_axes_keep_the_dark_frame_whatever_the_range_says(self) -> None:
        cubes, wavelengths = export_axes([0, 1, 2, 3], [0.0, 500.0, 550.0, 600.0], (1, 2), (540.0, 700.0), always=[0.0])
        self.assertEqual((cubes, wavelengths), ([1, 2], [0.0, 550.0, 600.0]))
        self.assertEqual(export_axes([0, 1], [0.0, 500.0], None, (700.0, 800.0), always=[0.0]), ([0, 1], []))  # no spectrum: nothing

    def test_skipped_cubes_and_wavelengths_are_left_out_with_or_without_a_range(self) -> None:
        cubes, wavelengths = [0, 1, 2, 3], [0.0, 500.0, 550.0, 600.0]
        self.assertEqual(export_axes(cubes, wavelengths, None, None, skip_cubes=[2], skip_wavelengths=[550.0]), ([0, 1, 3], [0.0, 500.0, 600.0]))
        self.assertEqual(export_axes(cubes, wavelengths, (1, 2), (500.0, 550.0), always=[0.0], skip_cubes=[2], skip_wavelengths=[500.0]),
                         ([1], [0.0, 550.0]))
        self.assertEqual(export_axes(cubes, wavelengths, (2, 2), None, skip_cubes=[2])[0], [])


class SliderMarginTests(unittest.TestCase):
    def test_the_margin_while_the_panel_is_open_is_a_share_of_the_range_and_at_least_two_ticks(self) -> None:
        values = [float(v) for v in range(60)]
        self.assertEqual(padded_bounds(values, (10.0, 20.0)), (8.0, 22.0))  # 11 ticks: 15 % rounds to 2
        self.assertEqual(padded_bounds(values, (10.0, 49.0)), (4.0, 55.0))  # 40 ticks: 6
        self.assertEqual(padded_bounds(values, (1.0, 2.0)), (0.0, 4.0))  # not past the first tick
        self.assertEqual(padded_bounds(values, (58.0, 59.0)), (56.0, 59.0))
        self.assertIsNone(padded_bounds(values, None))
        self.assertEqual(padded_bounds(values, (0.0, 59.0)), (0.0, 59.0))  # everything: nothing to limit

    def test_new_limits_wait_for_the_mouse_button_so_the_axis_does_not_move_under_the_pointer(self) -> None:
        window = AxisWindow()
        window.set_count(60)
        window.set_limits((10, 20))
        self.assertEqual(window.view(), (10.0, 20.0))
        owner = object()
        window.hold(owner)  # the button goes down on the slider
        window.set_limits((7, 33))
        self.assertEqual(window.view(), (10.0, 20.0))
        self.assertEqual(window.limits(), (10, 20))
        window.release(owner)
        self.assertEqual((window.view(), window.limits()), ((7.0, 33.0), (7, 33)))
        window.hold(owner)
        window.set_limits((7, 33))  # asked again with the same limits, nothing pending changes anything
        window.release(owner)
        self.assertEqual(window.view(), (7.0, 33.0))


class TimeTextTests(unittest.TestCase):
    def test_a_typed_time_is_read_the_way_it_is_written(self) -> None:
        for text, seconds in (("1:23:45", 5025.0), ("23:45", 1425.0), ("45", 45.0), ("1:05.5", 65.5), ("1:05,5", 65.5), (" 0:00 ", 0.0), ("-0:30", -30.0)):
            self.assertEqual(parse_elapsed_seconds(text), seconds, text)
        for text in ("", ":", "1::2", "1:2:3:4", "a", "1:xx", "1.5:30", "--1"):
            self.assertIsNone(parse_elapsed_seconds(text), text)


class PlotFollowsRangeTests(unittest.TestCase):
    """The Sensorgram and the Spectra open their view on the Range; what is drawn and computed does not change."""

    def test_the_spectra_y_range_fits_only_the_points_inside_the_wavelength_range(self) -> None:
        from types import SimpleNamespace

        from lspr_imaging_app.panels.spectra.plot import visible_y_range

        spectrum = SimpleNamespace(
            wavelengths_nm=np.array([500.0, 550.0, 600.0, 650.0]), values=np.array([9.0, 1.0, 2.0, -7.0]), errors=np.array([0.1, 0.5, np.nan, 0.1]),
            fit_wavelengths_nm=np.array([550.0, 600.0]), fit_values=np.array([0.5, 2.5]),
        )
        entries = [("a", "#ffffff", spectrum)]
        self.assertEqual(visible_y_range(entries, (540.0, 610.0), error_bars=False), (0.5, 2.5))
        self.assertEqual(visible_y_range(entries, (540.0, 610.0), error_bars=True), (0.5, 2.5))  # 1 - 0.5 = 0.5 too: the bar is drawn
        self.assertEqual(visible_y_range(entries, (500.0, 650.0), error_bars=False), (-7.0, 9.0))
        self.assertIsNone(visible_y_range(entries, (700.0, 800.0), error_bars=False))

    def test_the_spectra_plot_opens_on_the_range_in_nm_and_in_ev(self) -> None:
        from types import SimpleNamespace

        from lspr_imaging_app.panels.spectra.plot import SpectraPlot

        spectrum = SimpleNamespace(
            roi_id=1, wavelengths_nm=np.array([500.0, 550.0, 600.0, 650.0]), values=np.array([9.0, 1.0, 2.0, -7.0]), errors=np.zeros(4),
            fit_wavelengths_nm=None, fit_values=None, metric_wavelength_nm=None, metric_value=None,
        )
        plot = SpectraPlot()
        plot.show_spectra([("a", "#ffffff", spectrum)], error_bars=False)
        self.assertGreater(plot.plot_item().getViewBox().viewRange()[1][1], 8.0)  # everything
        plot.set_view_range_nm((540.0, 610.0))
        (x_low, x_high), (y_low, y_high) = plot.plot_item().getViewBox().viewRange()
        self.assertAlmostEqual(x_low, 540.0 - 0.02 * 70.0, places=6)
        self.assertAlmostEqual(x_high, 610.0 + 0.02 * 70.0, places=6)
        self.assertTrue(0.0 < y_low < 1.0 and 2.0 < y_high < 3.0)
        plot.set_x_unit("ev")
        (x_low, x_high), _y = plot.plot_item().getViewBox().viewRange()
        self.assertTrue(1.9 < x_low < 2.1 and 2.2 < x_high < 2.4)  # 610 nm = 2.03 eV, 540 nm = 2.30 eV
        plot.set_view_range_nm(None)
        self.assertGreater(plot.plot_item().getViewBox().viewRange()[1][1], 8.0)

    def test_the_sensorgram_opens_on_the_range_unless_the_plot_menu_pins_the_x_axis(self) -> None:
        from dataclasses import replace

        from lspr_imaging_app.domain.plot_axes import AxisOptions, PlotAxes
        from lspr_imaging_app.panels.sensorgram.plot import SensorgramPlot

        plot = SensorgramPlot()
        plot.resize(600, 400)
        plot.set_view_x_provider(lambda: (20.0, 40.0))
        plot._autoscale()
        x_low, x_high = plot._item.getViewBox().viewRange()[0]
        self.assertTrue(19.0 < x_low < 20.0 and 40.0 < x_high < 41.0, (x_low, x_high))
        pinned = PlotAxes(x=AxisOptions(low=0.0, high=100.0))
        plot._styler.set_axes(pinned)
        plot._autoscale()
        self.assertEqual(tuple(round(v, 6) for v in plot._item.getViewBox().viewRange()[0]), (0.0, 100.0))  # what was typed wins
        plot._styler.set_axes(replace(pinned, x=AxisOptions()))
        plot.set_view_x_provider(None)
        plot._autoscale()
        self.assertNotEqual(tuple(round(v) for v in plot._item.getViewBox().viewRange()[0]), (20, 40))


class RangePanelTests(unittest.TestCase):
    setUp = base.SliderSkipPanelTests.setUp
    tearDown = base.SliderSkipPanelTests.tearDown
    show = base.SliderSkipPanelTests.show

    def _key(self, slider, key) -> None:
        QTest.keyClick(slider, key)
        base._pump(0.05)

    def test_the_sliders_show_and_reach_only_the_range(self) -> None:
        self.show(3, 550.0)
        self.selection.set_cube_range((1, 4))
        self.selection.set_wavelength_range((500.0, 600.0))
        base._pump(0.2)
        self.assertEqual(self.cube_slider.axis_window().view(), (1.0, 4.0))
        self.assertEqual(self.wavelength_slider.axis_window().view(), (1.0, 3.0))
        self.assertIs(self.panel.navigation.roi_strip._window, self.cube_slider.axis_window())  # the rows under the slider follow
        self._key(self.cube_slider, Qt.Key.Key_End)
        self.assertEqual(self.selection.current_cube(), 4)
        self._key(self.cube_slider, Qt.Key.Key_Right)
        self.assertEqual(self.selection.current_cube(), 4)
        self._key(self.cube_slider, Qt.Key.Key_Home)
        self.assertEqual(self.selection.current_cube(), 1)
        self._key(self.wavelength_slider, Qt.Key.Key_Home)
        self.assertEqual(self.selection.current_wavelength(), 500.0)
        self._key(self.wavelength_slider, Qt.Key.Key_End)
        self.assertEqual(self.selection.current_wavelength(), 600.0)

    def test_a_jump_outside_the_range_still_works_and_the_rail_reaches_there_only_meanwhile(self) -> None:
        self.selection.set_cube(2)
        self.selection.set_cube_range((1, 3))
        base._pump(0.2)
        self.selection.set_cube(5)  # as a click in a plot does
        base._pump(0.1)
        self.assertEqual((self.selection.current_cube(), self.cube_slider.value()), (5, 5))
        self.assertEqual(self.cube_slider.axis_window().view(), (1.0, 5.0))
        self._key(self.cube_slider, Qt.Key.Key_Left)  # a gesture goes back into the range
        self.assertEqual(self.selection.current_cube(), 3)
        self.assertEqual(self.cube_slider.axis_window().view(), (1.0, 3.0))

    def test_play_and_steps_stay_inside_the_range(self) -> None:
        self.show(1, 500.0)
        self.selection.set_cube_range((1, 2))
        self.selection.set_wavelength_range((500.0, 550.0))
        base._pump(0.2)
        seen = []
        while self.panel.navigation.slideshow.step(1) and len(seen) < 20:
            seen.append((self.selection.current_cube(), self.selection.current_wavelength()))
        self.assertEqual(seen, [(1, 550.0), (2, 500.0), (2, 550.0)])
        self.show(0, 650.0)  # outside: a step forward comes into the range
        self.assertTrue(self.panel.navigation.slideshow.step(1))
        self.assertEqual((self.selection.current_cube(), self.selection.current_wavelength()), (1, 500.0))

    def test_the_menu_boxes_set_the_range_and_move_the_slider_there(self) -> None:
        button = self.panel.navigation.slider_ribbon.range_button
        button.opening.emit()
        row = button.panel.cubes
        self.assertEqual((row.low.chosen(), row.high.chosen()), (0, 5))
        self.assertFalse(row.all_button.isEnabled())
        row.low.setValue(2)
        base._pump(0.1)
        self.assertEqual((self.selection.cube_range(), self.selection.current_cube()), ((2, 5), 2))
        row.high.setValue(4)
        self.assertEqual((self.selection.cube_range(), self.selection.current_cube()), ((2, 4), 4))
        row.low.setValue(5)  # From passes To: To goes along
        self.assertEqual(self.selection.cube_range(), (5, 5))
        self.assertTrue(button.is_active())
        self.assertIn("1 of 6 cubes", button.toolTip())
        row.all_button.click()
        self.assertIsNone(self.selection.cube_range())
        self.assertFalse(button.is_active())
        wavelengths = button.panel.wavelengths
        wavelengths.low.lineEdit().setText("548")  # typed: the nearest wavelength there is
        wavelengths.low.interpretText()
        self.assertEqual(self.selection.wavelength_range(), (550.0, 650.0))

    def test_the_panel_stays_open_for_the_slider_and_the_slider_writes_into_the_entered_box(self) -> None:
        button = self.panel.navigation.slider_ribbon.range_button
        self.selection.set_cube_range((2, 4))
        base._pump(0.2)
        self.assertEqual(self.cube_slider.axis_window().view(), (2.0, 4.0))
        button.click()
        base._pump(0.1)
        self.assertTrue(button.is_open())
        self.assertEqual(self.cube_slider.axis_window().view(), (0.0, 5.0))  # the whole axis while the panel is open: a start can be dragged past the range
        row = button.panel.cubes
        self.assertEqual((row.low.chosen(), row.high.chosen()), (2, 4))
        self.assertIsNone(button.panel.active())
        self.selection.set_cube(5)  # no box entered yet: the slider writes nowhere
        self.assertEqual(self.selection.cube_range(), (2, 4))
        row.low.entered.emit()  # the box got the keyboard focus
        self.assertIs(button.panel.active()[1], row.low)
        self.assertEqual(self.selection.current_cube(), 2)  # entering moves the slider to its value
        self.selection.set_cube(1)  # the slider moves: the box and the range follow
        self.assertEqual((row.low.chosen(), self.selection.cube_range()), (1, (1, 4)))
        self.assertEqual(self.selection.current_cube(), 1)
        self._key(self.cube_slider, Qt.Key.Key_Left)
        self.assertEqual((row.low.chosen(), self.selection.cube_range()), (0, (0, 4)))
        self.selection.set_cube(5)  # past To: To goes along
        self.assertEqual(self.selection.cube_range(), (5, 5))
        self.assertEqual((row.low.chosen(), row.high.chosen()), (5, 5))
        self.selection.set_wavelength(550.0)  # another axis: the wavelength boxes are not entered
        self.assertIsNone(self.selection.wavelength_range())
        wavelengths = button.panel.wavelengths
        wavelengths.high.entered.emit()
        self.selection.set_wavelength(600.0)
        self.assertEqual(self.selection.wavelength_range(), (0.0, 600.0))
        button.close_panel()  # the tick button, Esc and the icon all end here
        base._pump(0.1)
        self.assertFalse(button.is_open())
        self.assertIsNone(button.panel.active())
        self.selection.set_cube(3)  # closed: the slider does not write into a box any more
        self.assertEqual(self.selection.cube_range(), (5, 5))

    def test_the_panel_closes_with_its_tick_button_esc_and_the_icon(self) -> None:
        button = self.panel.navigation.slider_ribbon.range_button
        window = button._window
        button.click()
        self.assertTrue(window.isVisible())
        window.ok_button.click()
        self.assertFalse(window.isVisible())
        button.click()
        QTest.keyClick(window, Qt.Key.Key_Escape)
        self.assertFalse(window.isVisible())
        button.click()
        button.click()
        self.assertFalse(window.isVisible())

    def test_the_cube_boxes_are_in_the_unit_the_cube_axis_shows(self) -> None:
        button = self.panel.navigation.slider_ribbon.range_button
        display, dataset = self.panel._cube_display, self.panel._dataset
        with mock.patch.object(display, "effective_mode", return_value=MODE_TIME), mock.patch.object(
            display, "label_for", side_effect=lambda cube: f"{int(cube) * 2}:00"
        ), mock.patch.object(dataset, "cube_start_seconds", side_effect=lambda cube: float(cube) * 120.0), mock.patch.object(
            display, "axis_title", return_value="Cube (t)"
        ):
            button.click()
            base._pump(0.1)
            row = button.panel.cubes
            self.assertEqual(row.title.text(), "Cube (t)")
            self.assertEqual((row.low.lineEdit().text(), row.high.lineEdit().text()), ("0:00", "10:00"))
            row.low.lineEdit().setText("5:00")  # typed: the cube that starts nearest to it
            row.low.interpretText()
            self.assertEqual(self.selection.cube_range(), (2, 5))
            row.high.lineEdit().setText("6:30")  # between 6:00 (cube 3) and 8:00 (cube 4): the nearer one
            row.high.interpretText()
            self.assertEqual(self.selection.cube_range(), (2, 3))
            row.low.entered.emit()
            self.selection.set_cube(1)
            self.assertEqual((row.low.lineEdit().text(), self.selection.cube_range()), ("2:00", (1, 3)))
            row.all_button.click()
            self.assertEqual((row.low.lineEdit().text(), row.high.lineEdit().text()), ("0:00", "10:00"))  # "all" keeps the unit
            button.close_panel()
        button.click()  # back in cube numbers
        self.assertEqual(button.panel.cubes.low.lineEdit().text(), "0")
        button.close_panel()

    def test_the_slider_menu_offers_only_range_entries_that_change_something(self) -> None:
        def entries() -> dict:
            menu = QMenu()
            self.addCleanup(menu.deleteLater)
            add_range_actions(menu, self.panel, self.cube_slider)
            submenus = [a.menu() for a in menu.actions() if a.menu() is not None]
            self.assertEqual([m.title() for m in submenus], ["Range"] if submenus else [])  # one "Range" entry, the commands under it
            return {a.text(): a for m in submenus for a in m.actions()}

        self.selection.set_cube(0)
        self.assertEqual(list(entries()), ["End here (cube 0)"])  # "start here" at the first cube would change nothing
        self.selection.set_cube(2)
        entries()["Start here (cube 2)"].trigger()
        self.selection.set_cube(4)
        entries()["End here (cube 4)"].trigger()
        self.assertEqual(self.selection.cube_range(), (2, 4))
        self.assertTrue(all(not a.icon().isNull() for a in entries().values()))
        entries()["All cubes in the range"].trigger()
        self.assertIsNone(self.selection.cube_range())

    def test_the_slider_menu_names_the_cube_in_the_unit_the_axis_shows(self) -> None:
        from unittest import mock

        menu = QMenu()
        self.addCleanup(menu.deleteLater)
        self.selection.set_cube(2)
        with mock.patch.object(self.panel._cube_display, "label_for", side_effect=lambda cube: f"0:0{cube}:00"):  # start-time mode
            add_range_actions(menu, self.panel, self.cube_slider)
        submenu = next(a.menu() for a in menu.actions() if a.menu() is not None)
        self.assertIn("Start here (0:02:00)", [a.text() for a in submenu.actions()])

    def test_another_dataset_starts_with_everything_new_metadata_keeps_the_range(self) -> None:
        self.selection.set_cube_range((1, 3))
        self.dataset.metadata_changed.emit(self.dataset._dataset)  # new acquisition metadata
        self.dataset.dataset_loaded.emit(self.dataset._dataset)  # the same dataset opened again
        base._pump(0.2)
        self.assertEqual(self.selection.cube_range(), (1, 3))
        self.assertEqual(self.cube_slider.axis_window().view(), (1.0, 3.0))
        other = Path(self._tmp.name) / "other"
        other.mkdir()
        self.dataset.load_dataset(base._write_dataset(other))
        base._pump(0.4)
        self.assertIsNone(self.selection.cube_range())
        self.assertEqual(self.cube_slider.axis_window().view(), (0.0, 5.0))


class RangeExportTests(unittest.TestCase):
    setUp = base.SliderSkipPanelTests.setUp
    tearDown = base.SliderSkipPanelTests.tearDown

    def test_the_export_tab_follows_the_range_only_when_switched_on(self) -> None:
        tab = ExportTab(self.dataset, selection=self.selection, frame_roles=self.roles)
        self.addCleanup(tab.deleteLater)
        everything = (list(range(6)), list(base._WAVELENGTHS))
        self.selection.set_cube_range((2, 3))
        self.selection.set_wavelength_range((550.0, 600.0))
        self.assertEqual(tab.export_axes(), everything)  # off
        tab._range_button.setChecked(True)
        self.assertEqual(tab.export_axes(), ([2, 3], [0.0, 550.0, 600.0]))  # the dark frame comes along
        self.assertIn("2 of 6 cubes, 3 of 5 wavelengths", tab._range_button.toolTip())
        self.selection.clear_ranges()
        self.assertEqual(tab.export_axes(), everything)

    def test_skip_excluded_leaves_the_ignored_cubes_and_wavelengths_out_only_when_switched_on(self) -> None:
        tab = ExportTab(self.dataset, selection=self.selection, frame_roles=self.roles)
        self.addCleanup(tab.deleteLater)
        everything = (list(range(6)), list(base._WAVELENGTHS))
        self.roles.set_cube_ignored(2, True)
        self.roles.set_wavelength_ignored(550.0, True)
        self.assertEqual(tab.export_axes(), everything)  # off
        self.assertIsNone(tab._exported_part(*tab.export_axes()))
        tab._skip_excluded_button.setChecked(True)
        self.assertEqual(tab.export_axes(), ([0, 1, 3, 4, 5], [0.0, 500.0, 600.0, 650.0]))
        self.assertIn("1 cube and 1 wavelength are left out", tab._skip_excluded_button.toolTip())
        tab._range_button.setChecked(True)
        self.selection.set_cube_range((1, 3))
        self.assertEqual(tab.export_axes()[0], [1, 3])  # both at once
        self.selection.clear_ranges()
        self.roles.clear_all_ignores()
        self.assertEqual(tab.export_axes(), everything)
        self.assertIsNone(tab._exported_part(*tab.export_axes()))

    def test_the_export_button_passes_the_part_to_the_export_and_writes_no_empty_images(self) -> None:
        tab = ExportTab(self.dataset, selection=self.selection, frame_roles=self.roles)
        self.addCleanup(tab.deleteLater)
        base._pump(0.5)
        self.roles.set_cube_ignored(0, True)
        tab._skip_excluded_button.setChecked(True)
        asked: dict = {}
        with mock.patch.object(QFileDialog, "getExistingDirectory", return_value=self._tmp.name), \
                mock.patch.object(tab, "_check_layout_for_drive", return_value=True), \
                mock.patch.object(self.dataset, "export_to_ome_zarr", side_effect=lambda destination, **kwargs: asked.update(kwargs)):
            tab._on_export_clicked()
        self.assertEqual(asked["only_spectral_cubes"], [1, 2, 3, 4, 5])
        self.assertNotIn("skip_excluded", asked)  # that engine switch writes empty planes; a skipped image is simply not in the stack

    def test_a_part_keeps_its_cube_numbers_wavelengths_and_every_pixel(self) -> None:
        source = self.dataset._dataset
        for mode in ("per_image", "per_spectral_cube"):
            written = export_ome_zarr_dataset(
                source, Path(self._tmp.name) / f"part_{mode}.ome.zarr", shard_mode=mode,
                only_spectral_cubes=[2, 3, 5], only_wavelengths_nm=[0.0, 550.0, 600.0],
            )
            part = load_ome_zarr_dataset(written)
            self.assertEqual((part.spectral_cube_indices, part.wavelengths_nm), ([2, 3, 5], [0.0, 550.0, 600.0]))
            by_key = {(r.key.spectral_cube_index, r.key.wavelength_nm): r for r in source.records}
            self.assertEqual(len(part.records), 9)
            for record in part.records:
                key = (record.key.spectral_cube_index, record.key.wavelength_nm)
                np.testing.assert_array_equal(load_image_array(str(record.path)), load_image_array(str(by_key[key].path)))

    def test_a_cube_that_is_not_there_or_an_empty_choice_is_refused(self) -> None:
        for choice in ({"only_spectral_cubes": [99]}, {"only_wavelengths_nm": []}):
            with self.assertRaises(ValueError):
                export_ome_zarr_dataset(self.dataset._dataset, Path(self._tmp.name) / "no.ome.zarr", **choice)


class ExportedPartTests(unittest.TestCase):
    """The whole way: scan a dataset, export a part of it with its session, open the part, scan that. Cube numbers do not start at 0."""

    def _modules(self):
        m = app_rewrite._build_modules()
        row, finished = AnalysisTab(), []
        analysis_scan_wiring.wire_analysis_scan(m, row, UiStateStore({}))
        m.analysis_scan.task_finished.connect(lambda *args: finished.append(args))
        self.addCleanup(m.analysis_scan.shutdown)
        self.addCleanup(row.deleteLater)
        return m, row, finished

    def _scan(self, m, row, finished) -> "scan_store.StoredScan":
        finished.clear()
        row.run_button.click()
        rows._pump(lambda: bool(finished))
        self.assertEqual(finished[0][1], "completed", finished[0])
        home = Path(m.dataset.dataset_home())
        return scan_store.read_scan(home / "sessions" / m.session_coordinator.active_session_id() / "analysis" / scan_store.FILE_NAME)

    def _source(self):
        """A dataset in a temporary folder, opened, with two ROIs."""
        scan_in_process(self)
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "src").mkdir()
        m, row, finished = self._modules()
        m.dataset.load_dataset(base._write_dataset(root / "src"))
        m.roi_toolbox.add_roi(6.0, 7.0, sample_diameter_px=4.0)
        m.roi_toolbox.add_roi(13.0, 9.0, sample_diameter_px=4.0)
        return root, m, row, finished

    def _mask_from(self, m, frame) -> None:
        raw_mask = np.zeros((16, 20), dtype=bool)
        raw_mask[6:8, 5:7] = True
        m.mask.set_mask_change(frame, "persistent", raw_mask)

    def _export_with_session(self, root, m, **part):
        carried: list = []
        m.session_carry.carried.connect(carried.append)
        m.session_carry.failed.connect(carried.append)
        m.session_carry.prepare(ExportTransform(m.geometry.settings(), (16, 20), frame=None))
        written = export_ome_zarr_dataset(
            m.dataset._dataset, root / "part.ome.zarr",
            preprocessing=m.geometry.settings() if m.geometry.settings().image_tools_enabled else None, **part,
        )
        m.session_carry.start(written)
        rows._pump(lambda: bool(carried))
        self.assertNotIsInstance(carried[0], str, str(carried[0]))
        m2, row2, finished2 = self._modules()
        m2.dataset.load_dataset(load_ome_zarr_dataset(written))
        rows._pump(lambda: len(m2.roi_toolbox.rois()) == 2 and not m2.session_load.is_running())  # the session loads on a thread
        rows._pump_a_little()
        self.assertEqual(len(m2.roi_toolbox.rois()), 2)
        return m2, row2, finished2

    def _assert_the_same_numbers(self, part, full) -> None:
        cubes = [full.cube_indices.index(c) for c in part.cube_indices]
        wavelengths = [full.wavelength_nm.index(w) for w in part.wavelength_nm]
        for method, values in part.values.items():
            np.testing.assert_array_equal(values, full.values[method][np.ix_(cubes, [0, 1], wavelengths)], err_msg=method)
        np.testing.assert_array_equal(part.n_valid, full.n_valid[np.ix_(cubes, [0, 1], wavelengths)])

    def test_a_part_with_its_session_opens_and_scans_to_the_same_numbers(self) -> None:
        root, m, row, finished = self._source()
        self._mask_from(m, (1, 500.0))  # starts before the part: it still holds inside it
        full = self._scan(m, row, finished)
        m.selection.set_cube(0)  # outside the part: the carried session must still open on a cube it has
        m.selection.set_wavelength(650.0)
        m2, row2, finished2 = self._export_with_session(root, m, only_spectral_cubes=[2, 3, 4], only_wavelengths_nm=[0.0, 550.0, 600.0])
        self.assertEqual(list(m2.dataset.spectral_cubes()), [2, 3, 4])
        self.assertIn(m2.selection.current_cube(), (2, 3, 4))
        part = self._scan(m2, row2, finished2)
        self.assertEqual((part.cube_indices, part.wavelength_nm), ((2, 3, 4), (550.0, 600.0)))  # the dark frame is not scanned
        self._assert_the_same_numbers(part, full)
        self.assertTrue((part.n_masked > 0).any())

    def test_a_part_without_the_ignored_images_scans_to_the_same_numbers(self) -> None:
        root, m, row, finished = self._source()
        m.frame_roles.set_cube_ignored(2, True)
        m.frame_roles.set_wavelength_ignored(550.0, True)
        self._mask_from(m, (2, 500.0))  # starts on the cube that is left out: it still holds from there on
        full = self._scan(m, row, finished)
        tab = ExportTab(m.dataset, selection=m.selection, frame_roles=m.frame_roles)
        self.addCleanup(tab.deleteLater)
        tab._skip_excluded_button.setChecked(True)
        m2, row2, finished2 = self._export_with_session(root, m, **tab._exported_part(*tab.export_axes()))
        self.assertEqual(list(m2.dataset.spectral_cubes()), [0, 1, 3, 4, 5])
        self.assertEqual(list(m2.dataset.wavelengths()), [0.0, 500.0, 600.0, 650.0])
        part = self._scan(m2, row2, finished2)
        self._assert_the_same_numbers(part, full)
        self.assertEqual((part.n_masked > 0).reshape(5, -1).any(axis=1).tolist(), [False, False, True, True, True])


if __name__ == "__main__":
    unittest.main()
