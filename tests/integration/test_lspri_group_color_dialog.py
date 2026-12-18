"""The "Color groups…" window (ROI / Groups table, 2026-12-18): built offscreen, never shown with exec(); its
controls are set directly and Apply / OK clicked. The colours themselves are pinned in `test_lspri_group_coloring.py`."""

from __future__ import annotations

import sys
import unittest

from PyQt6 import QtWidgets
from PyQt6.QtWidgets import QDialogButtonBox

_APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

from tests._paths import REPO_ROOT, ensure_repo_paths  # noqa: E402

ensure_repo_paths()
APP_SRC = REPO_ROOT / "apps" / "LSPRi" / "eva" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

from lspr_imaging_app.panels.roi_table.group_color_dialog import GroupColorDialog, group_positions  # noqa: E402
from lspr_imaging_app.roi import RoiToolbox  # noqa: E402
from lspr_imaging_app.roi.group_coloring import (  # noqa: E402
    MEMBERS_SAME,
    MEMBERS_SHADES,
    MODE_GRADIENT,
    ORDER_X,
    GroupColoring,
    group_colors,
)
from lspr_imaging_app.undo import undo_manager  # noqa: E402

TARGETS = [
    ("Selected groups (2)", [("g1", (50.0, 0.0)), ("g2", (10.0, 0.0))]),
    ("All groups (3)", [("g1", (50.0, 0.0)), ("g2", (10.0, 0.0)), ("g3", None)]),
]


class GroupColorDialogTests(unittest.TestCase):
    def setUp(self) -> None:
        self.applied: list[tuple[dict, bool, bool]] = []
        self.dialog = GroupColorDialog(None, TARGETS, GroupColoring(), lambda colors, shades, references: self.applied.append((colors, shades, references)))

    def tearDown(self) -> None:
        self.dialog.deleteLater()

    def test_palette_by_default_with_shades_and_the_first_target(self) -> None:
        self.assertEqual(self.dialog.colors(), dict(zip(("g1", "g2"), group_colors([(50.0, 0.0), (10.0, 0.0)], GroupColoring()))))
        self.dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Apply).click()
        self.assertEqual(self.applied, [(self.dialog.colors(), True, False)], "reference ROIs keep their colour by default")

    def test_switching_to_gradient_shows_its_options_and_members_take_the_group_colour(self) -> None:
        form = self.dialog._form
        self.assertFalse(form.isRowVisible(self.dialog._gradient))
        self.dialog._gradient_mode.click()
        self.assertTrue(form.isRowVisible(self.dialog._gradient))
        self.assertTrue(form.isRowVisible(self.dialog._repeats))
        self.assertFalse(form.isRowVisible(self.dialog._palette))
        options = self.dialog.options()
        self.assertEqual((options.mode, options.members), (MODE_GRADIENT, MEMBERS_SAME))
        self.dialog._target.setCurrentIndex(1)
        self.assertEqual(list(self.dialog.colors()), ["g1", "g2", "g3"])
        self.dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok).click()
        self.assertEqual(len(self.applied), 1)
        self.assertFalse(self.applied[0][1], "gradient: members in the group's colour")

    def test_options_come_back_as_given(self) -> None:
        given = GroupColoring(mode=MODE_GRADIENT, gradient="magma", order=ORDER_X, reverse=True, start=0.1, end=0.9, repeats=3, members=MEMBERS_SHADES, include_references=True)
        dialog = GroupColorDialog(None, TARGETS, given, lambda *_: None)
        self.assertEqual(dialog.options(), given)
        dialog.deleteLater()

    def test_the_reference_switch_reaches_the_command_and_is_remembered(self) -> None:
        self.dialog._references.click()
        self.dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Apply).click()
        self.assertTrue(self.applied[-1][2])
        self.assertTrue(GroupColoring.from_payload(self.dialog.options().to_payload()).include_references)
        self.assertFalse(GroupColoring.from_payload({}).include_references)


class GroupPositionsTests(unittest.TestCase):
    def test_mean_centre_of_each_group(self) -> None:
        toolbox = RoiToolbox()
        for x in (10.0, 20.0, 100.0):
            toolbox.add_roi(x, 5.0, sample_diameter_px=6.0)
        a = toolbox.group_rois((1, 2), "A")
        b = toolbox.create_group("empty")
        positions = group_positions(toolbox, None)
        self.assertEqual(positions[a], (15.0, 5.0))
        self.assertIsNone(positions[b])
        undo_manager.clear()


if __name__ == "__main__":
    unittest.main()
