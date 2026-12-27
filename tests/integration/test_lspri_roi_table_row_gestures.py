"""The ROI table's selection gestures with real mouse and key events, one test per row of the gesture table in
`apps/LSPRi/eva/docs/roi_table_own_selection_plan_2026-12-26.md` (the rules alone: `tests/unit/test_lspri_roi_table_row_selection.py`).

The table keeps its own row selection; Qt's selection model holds none. Every test ends by checking that (a tripwire: a later change cannot bring the second copy back
unnoticed). Offscreen: nothing here judges how the table looks.
"""

from __future__ import annotations

import sys
import unittest
from unittest import mock

from PyQt6 import QtWidgets
from PyQt6.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt6.QtGui import QMouseEvent
from PyQt6.QtTest import QTest

_APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

from tests._paths import REPO_ROOT, ensure_repo_paths, skip_if_lspri_rewrite_absent  # noqa: E402

ensure_repo_paths()

APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

try:
    from lspr_imaging_app.image_tools import GeometryModule
    from lspr_imaging_app.panels.roi_table import RoiTablePanel
    from lspr_imaging_app.panels.roi_table.rows import COLUMN_NAME, COLUMN_X
    from lspr_imaging_app.roi import RoiToolbox
    from lspr_imaging_app.selection import SelectionModule
    from lspr_imaging_app.undo import undo_manager
except ImportError as exc:  # pragma: no cover - depends on the checked-out branch
    skip_if_lspri_rewrite_absent(exc)
    raise

CTRL, SHIFT, NONE = Qt.KeyboardModifier.ControlModifier, Qt.KeyboardModifier.ShiftModifier, Qt.KeyboardModifier.NoModifier
LEFT, RIGHT = Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton


class _GestureCase(unittest.TestCase):
    """Nine ROIs in three groups A (1-3), B (4-6), C (7-9), all open, the table shown."""

    def setUp(self) -> None:
        undo_manager.clear()
        self.toolbox = RoiToolbox()
        self.selection = SelectionModule()
        for i in range(9):
            self.toolbox.add_roi(10.0 + 10.0 * i, 5.0, sample_diameter_px=6.0)
        for name, ids in (("A", (1, 2, 3)), ("B", (4, 5, 6)), ("C", (7, 8, 9))):
            self.toolbox.group_rois(ids, name)
        self.panel = RoiTablePanel(self.toolbox, self.selection, GeometryModule())
        self.panel.resize(700, 600)
        self.panel.show()
        self.panel.refresh_now()
        _APP.processEvents()
        self.tree, self.model = self.panel._tree, self.panel._model
        self.groups = {group.name: group.group_id for group in self.toolbox.groups()}

    def tearDown(self) -> None:
        self.assertEqual(len(self.tree.selectionModel().selection()), 0, "tripwire: Qt's selection model must hold nothing")
        self.panel.close()
        self.panel.deleteLater()
        undo_manager.clear()

    # -- where things are ---------------------------------------------------------------------------------------------------------

    def row_point(self, roi_id: int):
        return self.tree.visualRect(self.model.roi_index(roi_id, COLUMN_X)).center()

    def label_point(self, roi_id: int):
        """A row's label cell: a press on a *number* of a selected row picks cells instead (`mouse.roi_table.pick_cells`)."""
        return self.tree.visualRect(self.model.roi_index(roi_id, COLUMN_NAME)).center()

    def header_point(self, name: str):
        rect = self.tree.visualRect(self.model.group_index(self.groups[name]))
        return rect.center()

    def selected(self) -> set[int]:
        return set(self.selection.selected_roi_ids())

    def headers(self) -> set[str]:
        return set(self.tree.row_selection().headers)

    # -- gestures ------------------------------------------------------------------------------------------------------------------

    def click(self, point, modifiers=NONE, button=LEFT) -> None:
        QTest.mouseClick(self.tree.viewport(), button, modifiers, point)
        _APP.processEvents()

    def drag(self, start, end, modifiers=NONE) -> None:
        """Press at ``start``, move to ``end`` with the button held, release there (QTest's own move sends no buttons)."""
        viewport = self.tree.viewport()
        QTest.mousePress(viewport, LEFT, modifiers, start)
        middle = (start + end) / 2
        for point in (middle, end):
            QtWidgets.QApplication.sendEvent(
                viewport, QMouseEvent(QEvent.Type.MouseMove, QPointF(point), QPointF(viewport.mapToGlobal(point)), Qt.MouseButton.NoButton, LEFT, modifiers)
            )
        QTest.mouseRelease(viewport, LEFT, modifiers, end)
        _APP.processEvents()

    def key(self, key, modifiers=NONE) -> None:
        self.tree.setFocus()
        QTest.keyClick(self.tree, key, modifiers)
        _APP.processEvents()


class MouseTest(_GestureCase):
    def test_a_click_selects_only_that_row_and_moves_the_current_cell_there(self) -> None:
        self.selection.set_roi_selection({1, 2})
        self.click(self.row_point(5))
        self.assertEqual(self.selected(), {5})
        self.assertEqual(self.model.roi_id(self.tree.currentIndex()), 5)

    def test_ctrl_click_adds_a_row_then_takes_it_out(self) -> None:
        self.click(self.row_point(2))
        self.click(self.row_point(5), CTRL)
        self.assertEqual(self.selected(), {2, 5})
        self.click(self.row_point(2), CTRL)
        self.assertEqual(self.selected(), {5})

    def test_shift_click_selects_from_the_anchor_and_ctrl_shift_adds(self) -> None:
        self.click(self.row_point(1))
        self.click(self.row_point(3), SHIFT)
        self.assertEqual(self.selected(), {1, 2, 3})
        self.click(self.row_point(8))
        self.click(self.row_point(9), CTRL | SHIFT)
        self.assertEqual(self.selected(), {8, 9})
        self.click(self.row_point(5), CTRL)  # anchor 5
        self.click(self.row_point(6), CTRL | SHIFT)
        self.assertEqual(self.selected(), {5, 6, 8, 9})

    def test_a_shift_range_over_a_header_picks_the_whole_group(self) -> None:
        self.click(self.row_point(3))
        self.click(self.row_point(4), SHIFT)  # passes B's header
        self.assertEqual(self.selected(), {3, 4, 5, 6})
        self.assertEqual(self.headers(), {self.groups["B"]})

    def test_a_shift_range_over_a_collapsed_group_takes_its_members(self) -> None:
        self.tree.collapse(self.model.group_index(self.groups["B"]))
        _APP.processEvents()
        self.click(self.row_point(3))
        self.click(self.row_point(7), SHIFT)
        self.assertEqual(self.selected(), {3, 4, 5, 6, 7, 8, 9}, "B's members have no rows on screen; C's header is passed too")

    def test_a_click_on_a_header_selects_its_group(self) -> None:
        self.click(self.header_point("C"))
        self.assertEqual(self.selected(), {7, 8, 9})
        self.assertEqual(self.headers(), {self.groups["C"]})
        self.assertEqual(self.panel._selected_group_ids(), [self.groups["C"]])

    def test_a_click_on_one_of_several_selected_rows_waits_for_the_release(self) -> None:
        self.selection.set_roi_selection({4, 5, 6})
        viewport = self.tree.viewport()
        QTest.mousePress(viewport, LEFT, NONE, self.label_point(5))
        _APP.processEvents()
        self.assertEqual(self.selected(), {4, 5, 6}, "on press nothing changes (it may be a drag of the selected ROIs)")
        QTest.mouseRelease(viewport, LEFT, NONE, self.label_point(5))
        _APP.processEvents()
        self.assertEqual(self.selected(), {5}, "released with no drag: only that row")

    def test_a_drag_from_a_row_selects_the_rows_passed_and_shrinks_back(self) -> None:
        self.drag(self.row_point(1), self.row_point(3))
        self.assertEqual(self.selected(), {1, 2, 3})
        self.drag(self.row_point(7), self.row_point(9))
        self.assertEqual(self.selected(), {7, 8, 9}, "a new drag replaces the selection")

    def test_a_ctrl_drag_adds_the_rows_passed(self) -> None:
        self.click(self.row_point(1))
        self.drag(self.row_point(7), self.row_point(8), CTRL)
        self.assertEqual(self.selected(), {1, 7, 8})

    def test_a_drag_from_a_selected_row_moves_the_selected_rois(self) -> None:
        self.selection.set_roi_selection({2, 3})
        with mock.patch.object(type(self.tree), "startDrag") as start:
            self.drag(self.label_point(2), self.label_point(8))
        start.assert_called_once()
        self.assertEqual(self.selected(), {2, 3}, "dragging selected rows does not select others")

    def test_the_drag_carries_the_selected_rois(self) -> None:
        self.selection.set_roi_selection({2, 3, 7})
        captured: list[bytes] = []
        with mock.patch("lspr_imaging_app.panels.roi_table.view.QDrag") as drag_class:
            drag_class.return_value.setMimeData.side_effect = lambda data: captured.append(bytes(data.data("application/x-lspr-roi-ids")))
            self.tree.startDrag(Qt.DropAction.MoveAction)
        self.assertEqual(captured, [b"[2, 3, 7]"])

    def test_a_right_click_selects_a_row_that_is_not_selected_and_keeps_one_that_is(self) -> None:
        self.selection.set_roi_selection({4, 5})
        with mock.patch("lspr_imaging_app.panels.roi_table.panel.QMenu.exec"):
            self.click(self.row_point(5), button=RIGHT)
            self.assertEqual(self.selected(), {4, 5}, "the menu acts on the selection")
            self.click(self.row_point(8), button=RIGHT)
            self.assertEqual(self.selected(), {8})

    def test_a_click_below_the_last_row_lets_go_of_the_selection(self) -> None:
        self.selection.set_roi_selection({4, 5})
        self.assertLess(self.row_point(9).y() + 30, self.tree.viewport().height(), "room below the last row")
        self.click(QPoint(40, self.tree.viewport().height() - 5))
        self.assertEqual(self.selected(), set())

    def test_a_locked_selection_refuses_a_click_and_stays_on_screen(self) -> None:
        refused: list[bool] = []
        self.selection.roi_selection_refused.connect(lambda: refused.append(True))
        self.selection.set_roi_selection({1, 2})
        self.selection.set_roi_selection_locked(True)
        self.click(self.row_point(7))
        self.assertEqual(self.selected(), {1, 2})
        self.assertEqual(self.tree.row_selection().rois, {1, 2}, "the table shows what the module holds")
        self.assertTrue(refused)
        self.assertEqual(self.model.roi_id(self.tree.currentIndex()), 7, "the current row still moves, so the keyboard keeps working")

    def test_the_chevron_opens_and_closes_without_selecting(self) -> None:
        header = self.model.group_index(self.groups["A"])
        left = self.tree.visualRect(header).left()
        point = self.header_point("A")
        point.setX(left + 4)
        self.click(point)
        self.assertFalse(self.tree.isExpanded(header))
        self.assertEqual(self.selected(), set())


class KeyTest(_GestureCase):
    def test_down_moves_and_selects_shift_extends_ctrl_only_moves(self) -> None:
        self.click(self.row_point(1))
        self.key(Qt.Key.Key_Down)
        self.assertEqual(self.selected(), {2})
        self.key(Qt.Key.Key_Down, SHIFT)
        self.assertEqual(self.selected(), {2, 3})
        self.key(Qt.Key.Key_Down, CTRL)
        self.assertEqual(self.selected(), {2, 3}, "Ctrl: only the current row moves")
        self.assertIsNotNone(self.tree.currentIndex())

    def test_ctrl_space_toggles_the_current_row_and_space_adds_it(self) -> None:
        self.click(self.row_point(1))
        self.key(Qt.Key.Key_Down, CTRL)
        self.key(Qt.Key.Key_Space, CTRL)
        self.assertEqual(self.selected(), {1, 2})
        self.key(Qt.Key.Key_Space, CTRL)
        self.assertEqual(self.selected(), {1})
        self.key(Qt.Key.Key_Space)
        self.key(Qt.Key.Key_Space)
        self.assertEqual(self.selected(), {1, 2}, "Space only adds")

    def test_ctrl_a_selects_every_listed_roi_and_picks_no_header(self) -> None:
        self.click(self.row_point(1))
        self.key(Qt.Key.Key_A, CTRL)
        self.assertEqual(self.selected(), set(range(1, 10)))
        self.assertEqual(self.headers(), set())

    def test_typing_letters_selects_nothing(self) -> None:
        self.toolbox.rename_group(self.groups["C"], "Zeta")
        self.panel.refresh_now()
        self.click(self.row_point(1))
        self.tree.setCurrentIndex(self.model.roi_index(1, COLUMN_NAME))
        self.key(Qt.Key.Key_Z)
        self.assertEqual(self.selected(), {1}, "decision D4: type-ahead moves the current row only")


if __name__ == "__main__":
    unittest.main()
