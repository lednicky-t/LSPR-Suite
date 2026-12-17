"""Tests for the View menu layout of the LSPRi rewrite (2026-10-19).

Panels (Show/Hide all, then one checkable entry per panel with Ctrl+1..5) sit
directly at the top of View - no "Panels" submenu - then Panel Presets, then
Theme at the bottom. ROI / Groups is listed right under Histogram. (Workflow
was the first panel, Ctrl+1, until it was retired 2026-11-11.)

A real `QApplication` built in-process, never `.exec()`; the window is the real
`build_main_window()`.
"""

from __future__ import annotations

import sys
import unittest

from PyQt6 import QtWidgets

_APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent  # noqa: E402

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.app_rewrite import build_main_window
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

_PANEL_ORDER = ["Image", "Histogram", "ROI / Groups", "Spectra", "Sensorgram"]
_PANELS = slice(2, 2 + len(_PANEL_ORDER))


class ViewMenuLayoutTest(unittest.TestCase):
    def setUp(self) -> None:
        self.window = build_main_window()
        view = next(a.menu() for a in self.window.menuBar().actions() if a.text() == "&View")
        self.entries = [a for a in view.actions() if not a.isSeparator()]

    def tearDown(self) -> None:
        self.window.close()

    def test_panels_come_first_in_the_requested_order(self) -> None:
        texts = [a.text() for a in self.entries]
        self.assertEqual(texts[:2], ["Show all panels", "Hide all panels"])
        self.assertEqual(texts[_PANELS], _PANEL_ORDER)
        self.assertNotIn("Workflow", texts, "the Workflow panel was retired 2026-11-11")

    def test_presets_follow_the_panels_and_theme_is_last(self) -> None:
        texts = [a.text() for a in self.entries]
        self.assertEqual(texts[_PANELS.stop:], ["Panel Presets", "Theme"])
        self.assertNotIn("Panels", texts, "the old Panels submenu must be gone")

    def test_shortcuts_follow_the_menu_order(self) -> None:
        shortcuts = {a.text(): a.shortcut().toString() for a in self.entries[_PANELS]}
        self.assertEqual(shortcuts, dict(zip(_PANEL_ORDER, ["Ctrl+1", "Ctrl+2", "Ctrl+3", "Ctrl+4", "Ctrl+5"])))

    def test_panel_entries_toggle_their_dock(self) -> None:
        self.window.show()
        _APP.processEvents()
        entry = next(a for a in self.entries if a.text() == "ROI / Groups")
        self.assertTrue(entry.isChecked())
        entry.trigger()
        _APP.processEvents()
        self.assertFalse(entry.isChecked())
        hide_all = next(a for a in self.entries if a.text() == "Hide all panels")
        show_all = next(a for a in self.entries if a.text() == "Show all panels")
        hide_all.trigger()
        _APP.processEvents()
        self.assertFalse(any(a.isChecked() for a in self.entries[_PANELS]))
        show_all.trigger()
        _APP.processEvents()
        self.assertTrue(all(a.isChecked() for a in self.entries[_PANELS]))


if __name__ == "__main__":
    unittest.main()


class ThemeSwitchTest(unittest.TestCase):
    """View -> Theme reaches every panel and every window of the main window (app_rewrite audit 2026-12-17, B1: the switch listed panels
    by type, missed the Histogram, and the Histogram kept the old theme until a restart)."""

    def setUp(self) -> None:
        self.window = build_main_window()
        view = next(a.menu() for a in self.window.menuBar().actions() if a.text() == "&View")
        theme = next(a.menu() for a in view.actions() if a.text() == "Theme")
        self.dark, self.bright = (next(a for a in theme.actions() if a.text() == name) for name in ("Dark", "Bright"))

    def tearDown(self) -> None:
        self.dark.trigger()  # the active theme is app-wide: leave it as the other tests expect
        self.window.close()

    def test_every_panel_and_window_is_refreshed(self) -> None:
        from lspr_imaging_app.app_wiring.theme_menu import themed_parts
        from lspr_imaging_app.panels.check_report_window import CheckReportWindow
        from lspr_imaging_app.panels.dataset_manager import DatasetManagerDialog
        from lspr_imaging_app.panels.dock_container import PanelContainer
        from lspr_imaging_app.panels.histogram import HistogramPanel
        from lspr_imaging_app.panels.image import ImagePanel
        from lspr_imaging_app.panels.log import LogPanel
        from lspr_imaging_app.panels.position_window import PositionWindow
        from lspr_imaging_app.panels.roi_table import RoiTablePanel
        from lspr_imaging_app.panels.roi_table.column_plot_window import ColumnPlotWindow
        from lspr_imaging_app.panels.sensorgram import SensorgramPanel
        from lspr_imaging_app.panels.sensorgram.bulk_plot import BulkPlotWindow
        from lspr_imaging_app.panels.sensorgram.lbl_plot import LblPlotWindow
        from lspr_imaging_app.panels.spectra import SpectraPanel

        parts = themed_parts(self.window)
        found = {type(part) for part in parts}
        for wanted in (ImagePanel, HistogramPanel, RoiTablePanel, SpectraPanel, SensorgramPanel, LogPanel, PanelContainer, BulkPlotWindow,
                       LblPlotWindow, ColumnPlotWindow, CheckReportWindow, PositionWindow, DatasetManagerDialog):
            self.assertIn(wanted, found, wanted.__name__)
        self.assertEqual(len(parts), len({id(part) for part in parts}), "each refreshed once")

    def test_the_histogram_follows_a_live_switch(self) -> None:
        from lspr_ui import get_active_theme

        from lspr_imaging_app.panels.histogram import HistogramPanel

        plot = self.window.findChild(HistogramPanel)._plot._plot_widget
        self.bright.trigger()
        self.assertEqual(plot.backgroundBrush().color().name().lower(), get_active_theme().toolbar_bg.lower())
        self.dark.trigger()
        self.assertEqual(plot.backgroundBrush().color().name().lower(), get_active_theme().toolbar_bg.lower())
