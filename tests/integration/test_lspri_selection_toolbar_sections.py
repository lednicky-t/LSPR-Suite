"""The selection toolbar's sections, divided by horizontal lines (2026-11-15, maintainer: "split left ribbon to sections with horizontal line
separator", "starting with lock/unlock, then selection tools rectangle, lasso, wand, draw ... then modes ... under it Histogram, Threshold,
contrast ..." and "deselect icon can be removed"). Reordered 2026-11-16 (maintainer): View on top, then the mode, the selection tools, the
threshold tools, the modifiers, and last one Lock / Unlock button.
"""

from __future__ import annotations

import sys
import unittest

from PyQt6 import QtWidgets
from PyQt6.QtCore import QPoint

_APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent  # noqa: E402

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.dataset import DatasetModule
    from lspr_imaging_app.image_tools import (
        ActiveToolModule,
        BackgroundModule,
        ChromaticModule,
        GeometryModule,
        MaskModule,
        MaskScopeModule,
    )
    from lspr_imaging_app.panels.image import ImagePanel
    from lspr_imaging_app.panels.image.wheel_tool_button import WheelToolButton
    from lspr_imaging_app.roi import RoiToolbox
    from lspr_imaging_app.selection import AreaSelectionMode, AreaSelectionModule, HighlightRangeModule, ReferenceFrameModule, SelectionModule
    from lspr_ui import get_active_theme
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise


class SelectionToolbarSectionsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.panel = ImagePanel(
            DatasetModule(), GeometryModule(), MaskModule(), ChromaticModule(), BackgroundModule(), RoiToolbox(),
            SelectionModule(), ActiveToolModule(), ReferenceFrameModule(), HighlightRangeModule(),
            mask_scope=MaskScopeModule(), area_selection=AreaSelectionModule(),
        )
        self.toolbar = self.panel._selection_tools.toolbar
        self.panel.resize(1100, 1000)  # tall: no scrolling, every button in its place
        self.panel.show()
        for _ in range(5):
            _APP.processEvents()

    def tearDown(self) -> None:
        self.panel._renderer.stop()
        self.panel.close()

    def _y(self, widget: QtWidgets.QWidget) -> int:
        return widget.mapTo(self.toolbar.column.content, QPoint(0, 0)).y()

    def _sections(self) -> list[list[QtWidgets.QWidget]]:
        toolbar, tool = self.toolbar, self.toolbar.tool_button
        return [  # the View button, pinned above the column, is the section before these
            [toolbar.mode_button],
            [tool(AreaSelectionMode.RECTANGLE), tool(AreaSelectionMode.LASSO), tool(AreaSelectionMode.WAND), tool(AreaSelectionMode.BRUSH)],
            [tool(AreaSelectionMode.HISTOGRAM), tool(AreaSelectionMode.THRESHOLD), tool(AreaSelectionMode.CONTRAST)],
            [toolbar.modify_button],
            [toolbar.lock_button],
        ]

    def test_the_buttons_are_in_the_asked_order_with_view_on_top_and_lock_last(self) -> None:
        view_top = self.toolbar.view_button.mapTo(self.toolbar, QPoint(0, 0)).y()
        self.assertLess(view_top, self.toolbar.column.geometry().top(), "View is above the column")
        flat = [self._y(w) for section in self._sections() for w in section]
        self.assertEqual(flat, sorted(flat), "top to bottom: mode, rectangle, lasso, wand, draw, histogram, threshold, contrast, modify, lock")
        self.assertEqual(len(set(flat)), len(flat))
        self.assertFalse(hasattr(self.toolbar, "unlock_button"), "Lock and Unlock are one button")

    def test_a_horizontal_line_divides_each_pair_of_sections(self) -> None:
        lines = self.toolbar._separators
        self.assertEqual(len(lines), 5, "one under the View button pinned above the column, and four between the five sections below it")
        self.assertFalse(self.toolbar.column.content.isAncestorOf(lines[0]))
        self.assertLess(lines[0].mapTo(self.toolbar, QPoint(0, 0)).y(), self.toolbar.column.geometry().top() + 1)
        self.assertGreater(lines[0].mapTo(self.toolbar, QPoint(0, 0)).y(), self.toolbar.view_button.geometry().bottom(), "under the View button")
        lines = lines[1:]
        sections = self._sections()
        for line, above, below in zip(lines, sections[:-1], sections[1:]):
            self.assertEqual(line.frameShape(), QtWidgets.QFrame.Shape.HLine)
            self.assertTrue(line.isVisible())
            self.assertGreater(self._y(line), self._y(above[-1]), "below the last button of the section above")
            self.assertLess(self._y(line), self._y(below[0]), "above the first button of the section below")
            self.assertLessEqual(line.width(), self.toolbar.width(), "narrower than the column")

    def test_no_line_sits_inside_a_section(self) -> None:
        for section in self._sections():
            ys = [self._y(w) for w in section]
            for line in self.toolbar._separators[1:]:  # the first is outside the column
                self.assertFalse(min(ys) < self._y(line) < max(ys), "a divider between two buttons of one section")

    def test_the_lines_are_drawn_in_the_themes_border_colour(self) -> None:
        for line in self.toolbar._separators:
            self.assertIn(get_active_theme().control_border, line.styleSheet())

    def test_the_deselect_button_and_the_single_value_button_are_gone(self) -> None:
        self.assertFalse(hasattr(self.toolbar, "deselect_button"))
        self.assertFalse(hasattr(self.toolbar, "value_button"))

    def test_only_the_wand_the_brush_and_the_threshold_buttons_read_the_wheel(self) -> None:
        """The wand's wheel switches its method, the brush's Freehand / Straight lines, the Threshold's Brighter / Darker. The other tool buttons
        must pass the wheel on, so the column scrolls over them."""
        wheel_tools = [
            mode for mode in AreaSelectionMode
            if mode is not AreaSelectionMode.ALL and isinstance(self.toolbar.tool_button(mode), WheelToolButton)
        ]
        self.assertEqual(wheel_tools, [AreaSelectionMode.WAND, AreaSelectionMode.BRUSH, AreaSelectionMode.THRESHOLD])
