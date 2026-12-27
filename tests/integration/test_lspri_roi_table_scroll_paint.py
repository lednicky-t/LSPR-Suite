"""The ROI table scrolls by moving the pixels it has drawn and draws only what comes into view (2026-12-27; a wheel notch drew the whole table again,
~45 ms at 3,374 ROIs, twice with the row hover), and a hover change draws only the two rows it touches. The screen must stay, pixel for pixel, what a
full repaint gives: every check compares the window's pixels with a repaint (numbers only; offscreen, nothing is looked at).
Record: apps/LSPRi/eva/docs/roi_table_scroll_paint_2026-12-27.md.
"""

from __future__ import annotations

import random
import sys
import unittest

import numpy as np
from PyQt6 import QtWidgets
from PyQt6.QtCore import QEvent, QObject, QPoint, QPointF, QRect, Qt
from PyQt6.QtGui import QImage, QMouseEvent, QWheelEvent

_APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent  # noqa: E402
from tests._qt_fonts import load_system_fonts  # noqa: E402

ensure_repo_paths()
load_system_fonts()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.domain.roi_shapes import Circle, Rectangle
    from lspr_imaging_app.image_tools import GeometryModule
    from lspr_imaging_app.panels.roi_table import RoiTablePanel
    from lspr_imaging_app.roi import RoiToolbox
    from lspr_imaging_app.selection import SelectionModule
    from lspr_imaging_app.undo import undo_manager
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise


class _Paints(QObject):
    """The regions the viewport is asked to paint."""

    def __init__(self) -> None:
        super().__init__()
        self.regions: list = []

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 - Qt's name
        if event.type() == QEvent.Type.Paint:
            self.regions.append(event.region())
        return False


class ScrollPaintTest(unittest.TestCase):
    """300 ROIs (circles, a few rectangles, some references: dots and Type pictograms near every edge) in 10 groups, some selected."""

    def setUp(self) -> None:
        undo_manager.clear()
        self.toolbox = RoiToolbox()
        self.selection = SelectionModule()
        for i in range(270):
            x, y = 20.0 + (i % 15) * 30.0, 20.0 + (i // 15) * 30.0
            if i % 13 == 4:
                self.toolbox.add_shaped_roi(x, y, Rectangle(14.0, 9.0, 0.0))
            else:
                self.toolbox.add_roi(x, y, sample_diameter_px=10.0)
        for j in range(30):
            self.toolbox.add_shaped_roi(20.0 + j * 15.0, 700.0, Circle(8.0), role="reference")
        ids = [r.area_roi_id for r in self.toolbox.rois()]
        for g in range(10):
            self.toolbox.group_rois(ids[g * 12:(g + 1) * 12], f"Group {g + 1}")
        self.selection.set_roi_selection(set(ids[150:260:4]))
        self.panel = RoiTablePanel(self.toolbox, self.selection, GeometryModule())
        self.panel.resize(560, 500)
        self.panel.show()
        self.panel.refresh_now()
        _APP.processEvents()
        self.tree = self.panel._tree
        self.viewport = self.tree.viewport()
        self.paints = _Paints()
        self.viewport.installEventFilter(self.paints)
        self.tree.verticalScrollBar().setValue(0)
        _APP.processEvents()

    def tearDown(self) -> None:
        self.viewport.removeEventFilter(self.paints)
        self.panel.close()
        self.panel.deleteLater()
        _APP.processEvents()

    def _screen(self) -> np.ndarray:
        image = _APP.primaryScreen().grabWindow(self.panel.winId()).toImage().convertToFormat(QImage.Format.Format_ARGB32)
        return np.frombuffer(image.bits().asstring(image.sizeInBytes()), np.uint8).copy()

    def _assert_same_as_a_full_repaint(self, label: str) -> None:
        shown = self._screen()
        self.viewport.repaint()
        _APP.processEvents()
        self.assertEqual(int(np.count_nonzero(shown != self._screen())), 0, f"{label}: the screen differs from a full repaint")

    def _hover_at(self, pos: QPointF) -> None:
        _APP.sendEvent(self.viewport, QMouseEvent(QEvent.Type.MouseMove, pos, self.viewport.mapToGlobal(pos), Qt.MouseButton.NoButton,
                                                  Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier))

    def _wheel(self, pos: QPointF, delta: int) -> None:
        _APP.sendEvent(self.viewport, QWheelEvent(pos, self.viewport.mapToGlobal(pos), QPoint(0, 0), QPoint(0, delta), Qt.MouseButton.NoButton,
                                                  Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False))

    def test_a_wheel_notch_draws_only_a_strip_and_the_rows_at_the_edges(self) -> None:
        pos = QPointF(20.0, self.viewport.height() / 2)  # over the first column: a wheel over a selected row's number would step the number
        for _ in range(4):
            self.paints.regions.clear()
            before = self.tree.verticalScrollBar().value()
            self._wheel(pos, -120)
            _APP.processEvents()
            self.assertGreater(self.tree.verticalScrollBar().value(), before)
            area = sum(_region_area(r) for r in self.paints.regions)
            self.assertGreater(area, 0, "the strip that came into view is drawn")
            self.assertLess(area, 0.5 * self.viewport.width() * self.viewport.height(), f"a notch drew {area} px of the viewport again")
        self._assert_same_as_a_full_repaint("after 4 notches down")

    def test_mixed_scrolls_with_the_pointer_moving_leave_the_screen_as_a_full_repaint(self) -> None:
        rng = random.Random(5)
        bar = self.tree.verticalScrollBar()
        for step in range(80):
            bar.setValue(bar.value() + rng.choice([3, 23, 46, 69, 120, 300, 900]) * rng.choice([-1, 1]))
            self._hover_at(QPointF(rng.uniform(0, self.viewport.width() - 1), rng.uniform(0, self.viewport.height() - 1)))
            _APP.processEvents()
            if step % 8 == 7:
                self._assert_same_as_a_full_repaint(f"after scroll {step}")

    def test_with_frozen_columns_scrolled_sideways_and_the_selection_locked(self) -> None:
        self.tree.set_frozen_upto(2)
        self.tree.horizontalScrollBar().setValue(120)
        self.tree.set_selection_locked(True)
        _APP.processEvents()
        rng = random.Random(9)
        bar = self.tree.verticalScrollBar()
        for step in range(40):
            bar.setValue(bar.value() + rng.choice([23, 69, 120]) * rng.choice([-1, 1]))
            self._hover_at(QPointF(rng.uniform(0, self.viewport.width() - 1), rng.uniform(0, self.viewport.height() - 1)))
            _APP.processEvents()
            if step % 8 == 7:
                self._assert_same_as_a_full_repaint(f"frozen, after scroll {step}")

    def test_a_hover_change_draws_the_two_rows_it_touches(self) -> None:
        self._hover_at(QPointF(20.0, 100.0))
        _APP.processEvents()
        self.paints.regions.clear()
        self._hover_at(QPointF(20.0, 300.0))
        _APP.processEvents()
        area = sum(_region_area(r) for r in self.paints.regions)
        row = self.tree.visualRect(self.tree.indexAt(QPoint(20, 300)))
        self.assertLessEqual(area, 2 * self.viewport.width() * row.height(), "only the row left and the row entered")
        self.assertGreater(area, 0)
        self._assert_same_as_a_full_repaint("after a hover change")
        self.paints.regions.clear()
        _APP.sendEvent(self.viewport, QEvent(QEvent.Type.Leave))
        _APP.processEvents()
        self._assert_same_as_a_full_repaint("after the pointer left")


def _region_area(region) -> int:
    """About how many pixels a region holds, line by line (a QRegion cannot be listed rectangle by rectangle in PyQt6); the table's updates are whole-width bands, so the
    width of each line's bounding rectangle is exact for them and too large otherwise."""
    bounds = region.boundingRect()
    return sum(region.intersected(QRect(bounds.left(), y, bounds.width(), 1)).boundingRect().width() for y in range(bounds.top(), bounds.bottom() + 1))


if __name__ == "__main__":
    unittest.main()
