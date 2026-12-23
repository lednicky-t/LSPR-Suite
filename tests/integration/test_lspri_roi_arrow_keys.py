"""Arrow keys on the Image view's ROIs tab with no tool armed (2026-12-19): an arrow selects the nearest ROI that way, Ctrl + arrow moves the selection by one image
pixel (one undo step for a run). A real panel; the key event goes through the same event filter the view's keys do. One process per file."""

from __future__ import annotations

import sys
import unittest

from PyQt6.QtCore import QEvent, Qt
from PyQt6.QtGui import QKeyEvent

from tests.integration import test_lspri_rewrite_roi_gestures as base
from tests.integration.test_lspri_rewrite_roi_gestures import ImageTool, undo_manager

_ARROWS = {"left": Qt.Key.Key_Left, "right": Qt.Key.Key_Right, "up": Qt.Key.Key_Up, "down": Qt.Key.Key_Down}


class RoiArrowKeyTests(unittest.TestCase):
    setUp = base.RoiGesturesTest.setUp  # three ROIs: 1 at (20, 20), 2 at (40, 30), 3 at (60, 45); ROIs tab, no tool
    tearDown = base.RoiGesturesTest.tearDown
    centre = base.RoiGesturesTest.centre

    def press(self, arrow: str, modifiers: Qt.KeyboardModifier = Qt.KeyboardModifier.NoModifier) -> bool:
        event = QKeyEvent(QEvent.Type.KeyPress, _ARROWS[arrow], modifiers)
        return bool(self.panel.eventFilter(self.panel.canvas.view, event))

    # -- an arrow selects the nearest ROI that way -------------------------------------------------------------------------------

    def test_an_arrow_selects_the_nearest_roi_in_that_direction(self) -> None:
        self.selection.set_roi_selection({1})
        self.assertTrue(self.press("right"))
        self.assertEqual(self.selection.selected_roi_ids(), frozenset({2}))
        self.assertTrue(self.press("right"))
        self.assertEqual(self.selection.selected_roi_ids(), frozenset({3}))
        self.assertTrue(self.press("left"))
        self.assertEqual(self.selection.selected_roi_ids(), frozenset({2}))
        self.assertTrue(self.press("up"))  # nothing above ROI 2 except ROI 1, up and to the left
        self.assertEqual(self.selection.selected_roi_ids(), frozenset({1}))

    def test_nothing_further_that_way_says_so_and_keeps_the_selection(self) -> None:
        said: list[str] = []
        self.panel.tool_status_changed.connect(said.append)
        self.selection.set_roi_selection({3})
        self.assertTrue(self.press("right"))
        self.assertEqual(self.selection.selected_roi_ids(), frozenset({3}))
        self.assertEqual(said, ["No ROI further that way."])

    def test_with_nothing_selected_the_arrow_is_not_used(self) -> None:
        self.selection.set_roi_selection(set())
        self.assertFalse(self.press("right"))
        self.assertFalse(self.press("right", Qt.KeyboardModifier.ControlModifier))

    def test_a_locked_selection_refuses_the_step(self) -> None:
        self.selection.set_roi_selection({1})
        self.selection.set_roi_selection_locked(True)
        refused: list[bool] = []
        self.selection.roi_selection_refused.connect(lambda: refused.append(True))
        self.press("right")
        self.assertEqual((self.selection.selected_roi_ids(), refused), (frozenset({1}), [True]))

    def test_a_hidden_roi_is_not_a_candidate(self) -> None:
        self.selection.set_roi_selection({1})
        self.selection.set_hidden_roi_resolver(lambda _types: frozenset({2}))
        self.selection.restore_hidden_roi_types({"sample"})  # the filter hides ROI 2 (whatever the type is called)
        self.press("right")
        self.assertEqual(self.selection.selected_roi_ids(), frozenset({3}))

    # -- Ctrl + arrow moves the selection by one pixel ---------------------------------------------------------------------------

    def test_ctrl_arrow_moves_every_selected_roi_by_one_pixel(self) -> None:
        self.selection.set_roi_selection({1, 2})
        ctrl = Qt.KeyboardModifier.ControlModifier
        self.assertTrue(self.press("right", ctrl))
        self.assertEqual((self.centre(1), self.centre(2), self.centre(3)), ((21.0, 20.0), (41.0, 30.0), (60.0, 45.0)))
        self.press("down", ctrl)
        self.press("up", ctrl)
        self.press("up", ctrl)
        self.press("left", ctrl)
        self.assertEqual((self.centre(1), self.centre(2)), ((20.0, 19.0), (40.0, 29.0)))
        self.assertEqual(self.selection.selected_roi_ids(), frozenset({1, 2}), "moving does not change the selection")

    def test_a_run_of_nudges_is_one_undo_step(self) -> None:
        self.selection.set_roi_selection({2})
        ctrl = Qt.KeyboardModifier.ControlModifier
        for _ in range(5):
            self.press("right", ctrl)
        self.assertEqual(self.centre(2), (45.0, 30.0))
        undo_manager.undo()
        self.assertEqual(self.centre(2), (40.0, 30.0))
        self.assertFalse(undo_manager.can_undo, "one entry, not one per key press")

    def test_another_selection_starts_another_undo_step(self) -> None:
        ctrl = Qt.KeyboardModifier.ControlModifier
        self.selection.set_roi_selection({1})
        self.press("right", ctrl)
        self.selection.set_roi_selection({3})
        self.press("right", ctrl)
        undo_manager.undo()
        self.assertEqual((self.centre(1), self.centre(3)), ((21.0, 20.0), (60.0, 45.0)))

    def test_the_move_is_in_image_pixels_whatever_the_zoom(self) -> None:
        self.panel.canvas.plot.vb.setRange(xRange=(0.0, 400.0), yRange=(0.0, 320.0), padding=0.0)
        self.selection.set_roi_selection({3})
        self.press("down", Qt.KeyboardModifier.ControlModifier)
        self.assertEqual(self.centre(3), (60.0, 46.0))

    # -- only on the ROIs tab with no tool ---------------------------------------------------------------------------------------

    def test_the_keys_are_left_alone_off_the_rois_tab_and_with_a_tool_armed(self) -> None:
        self.selection.set_roi_selection({1})
        self.panel.ribbon.tool_ribbon.set_category("Mask")
        self.assertFalse(self.press("right"))
        self.assertFalse(self.press("right", Qt.KeyboardModifier.ControlModifier))
        self.panel.ribbon.tool_ribbon.set_category("ROIs")
        self.active_tool.set_active(ImageTool.MEASURE, True)
        self.assertFalse(self.press("right"))
        self.assertEqual((self.selection.selected_roi_ids(), self.centre(1)), (frozenset({1}), (20.0, 20.0)))


if __name__ == "__main__":
    unittest.main()
    sys.exit(0)
